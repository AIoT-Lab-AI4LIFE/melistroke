import yaml
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from src.data_loader import DataLoader
from src.analyzer import ModelAnalyzer
from src.utils import set_seed
import os

def main():
    # 1. Load Config
    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)
    set_seed(42)

    # 2. Load Data & Tái tạo tập Test của Fold cuối cùng (Fold 5)
    print("Loading Data...")
    loader = DataLoader(config)
    X, y = loader.load_data()
    
    # Tái tạo split 5-Fold để lấy đúng index của Fold 5
    n_folds = config['cv_strategy']['n_folds']
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=config['cv_strategy']['random_state'])
    
    # Lấy Fold cuối cùng (Fold 5)
    for i, (pool_idx, test_idx) in enumerate(skf.split(X, y)):
        if i == n_folds - 1: # Là Fold cuối
            X_test = X.iloc[test_idx]
            y_test = y.iloc[test_idx]
            
            # Load file gốc để lấy subject_id cho Error Analysis
            df_raw = pd.read_csv(config['datasets']['mimic_stroke']['path'])
            df_test_raw = df_raw.iloc[test_idx]
            break

    print(f"Analyzing on Fold {n_folds} Test Set: {len(X_test)} samples.")

    # 3. Chọn Model để phân tích (Lấy từ Config)
    models_to_analyze = config['models_to_run']
    
    for model_name in models_to_analyze:
        print(f"\n{'='*20} ANALYZING: {model_name} {'='*20}")
        try:
            analyzer = ModelAnalyzer(config, model_name)
            
            # a. Vẽ Confusion Matrix
            analyzer.plot_confusion_matrix(X_test, y_test)
            
            # b. Phân tích Feature Importance (SHAP)
            analyzer.explain_features_shap(X_test, sample_size=100)
            
            # c. Xuất file Error Analysis
            analyzer.analyze_errors(X_test, y_test, df_test_raw)
            
            print(f"✅ Analysis for {model_name} completed.")
            
        except Exception as e:
            print(f"❌ Error analyzing {model_name}: {e}")

if __name__ == "__main__":
    main()