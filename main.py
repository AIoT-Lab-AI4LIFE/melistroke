import yaml
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import StratifiedKFold
from src.data_loader import DataLoader
from src.preprocessor import DataPreprocessor
from src.trainer import Trainer
from src.utils import setup_logger, set_seed

def main():
    # 1. Load Config
    with open("configs/config.yaml") as f: config = yaml.safe_load(f)
    set_seed(config['cv_strategy']['random_state'])
    logger = setup_logger(config['output']['log_dir'])
    
    # 2. Load Full Data
    loader = DataLoader(config)
    X, y = loader.load_data()
    
    # 3. Outer Loop: 5-Fold CV
    n_folds = config['cv_strategy']['n_folds']
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=config['cv_strategy']['random_state'])
    
    final_results = {} # Store list of metrics per model
    
    print(f"🚀 Starting {n_folds}-Fold Cross-Validation Benchmark...")
    print(f"   Datasets: {config.get('current_dataset')}")
    
    for fold, (pool_idx, test_idx) in enumerate(skf.split(X, y)):
        fold_id = fold + 1
        print(f"\n>>> OUTER FOLD {fold_id}/{n_folds} =============================")
        
        # Split Data
        X_pool, X_test = X.iloc[pool_idx], X.iloc[test_idx]
        y_pool, y_test = y.iloc[pool_idx], y.iloc[test_idx]
        
        # Init Preprocessor (Truyền explicit_cat_cols từ config)
        current_ds_name = config.get('current_dataset')
        cat_cols = config['datasets'][current_ds_name].get('categorical_columns', [])
        prep = DataPreprocessor(X_pool, explicit_cat_cols=cat_cols)
        
        # Init Trainer
        trainer = Trainer(X_pool, y_pool, X_test, y_test, prep, logger, config)
        
        # Run Models
        for model_name in config['models_to_run']:
            try:
                metrics = trainer.train_and_eval(model_name, fold_id)
                
                if model_name not in final_results: final_results[model_name] = []
                final_results[model_name].append(metrics)
            except Exception as e:
                logger.error(f"Failed to run {model_name} on Fold {fold_id}: {e}", exc_info=True)

    # 4. Final Report
    print("\n" + "="*50)
    print("FINAL BENCHMARK REPORT (Mean ± Std)")
    print("="*50)
    
    summary_data = []
    for model, metrics_list in final_results.items():
        # Tính trung bình các chỉ số
        avg_metrics = {k: np.mean([m[k] for m in metrics_list]) for k in metrics_list[0].keys()}
        std_auc = np.std([m['AUC'] for m in metrics_list])
        
        print(f"{model:<15} | AUC: {avg_metrics['AUC']:.4f} ± {std_auc:.4f}")
        
        row = {'Model': model}
        row.update({f"{k}_Mean": v for k, v in avg_metrics.items()})
        row['AUC_Std'] = std_auc
        summary_data.append(row)
        
    # Save CSV
    out_dir = config['output']['result_dir']
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(summary_data).to_csv(os.path.join(out_dir, "final_5fold_summary.csv"), index=False)
    print(f"\nSaved summary to {out_dir}/final_5fold_summary.csv")

if __name__ == "__main__":
    main()