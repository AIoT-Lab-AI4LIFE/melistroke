import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import StratifiedKFold
from src.utils import calculate_metrics

class OOFGenerator:
    def __init__(self, X, y, logger, config, folds=None):
        self.X = X  # Full Data
        self.y = y  # Full Labels
        self.logger = logger
        self.config = config
        
        # Nếu đã có snapshot fold_id (ưu tiên fairness với text splits)
        self.folds = folds
        self.n_folds = config['cv_strategy']['n_folds']
        self.seed = config['cv_strategy']['random_state']
        self.models_to_use = config['ensemble']['selected_models']
        # Cho phép override model_dir để dùng models đã train với snapshot
        self.model_dir = config['ensemble'].get(
            'model_dir', 
            os.path.join(config['output']['result_dir'], 'models')
        )

    def get_fold_predictions(self):
        """
        Thu thập dự đoán của các model theo từng Fold.
        Trả về: list của 5 dicts (mỗi dict chứa dự đoán của các models cho fold đó)
        """
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        
        all_folds_data = [] # Chứa thông tin từng fold: {model_name: preds, 'y_true': y_test}

        self.logger.info(f"🚀 Collecting predictions from {self.n_folds} folds for Ensemble...")

        # Nếu đã có fold assignments từ snapshot thì dùng trực tiếp
        if self.folds is not None:
            fold_splits = [
                (np.where(self.folds != (i + 1))[0], np.where(self.folds == (i + 1))[0])
                for i in range(self.n_folds)
            ]
        else:
            # Tái tạo lại các Fold y hệt main.py
            fold_splits = list(skf.split(self.X, self.y))

        for fold_id, (pool_idx, test_idx) in enumerate(fold_splits):
            fold_num = fold_id + 1
            X_test_fold = self.X.iloc[test_idx]
            y_test_fold = self.y.iloc[test_idx]
            
            fold_results = {'y_true': y_test_fold}
            
            for model_name in self.models_to_use:
                model_path = os.path.join(self.model_dir, f"{model_name}_fold{fold_num}.joblib")
                
                if os.path.exists(model_path):
                    pipeline = joblib.load(model_path)
                    # Predict xác suất cả 3 lớp (N_samples, 3)
                    if hasattr(pipeline, "predict_proba"):
                        probs = pipeline.predict_proba(X_test_fold) # Giữ nguyên shape (N, 3)
                    else:
                        # Fallback nếu model không có predict_proba (ít khi xảy ra)
                        # Tạo one-hot dummy
                        preds = pipeline.predict(X_test_fold)
                        n_classes = 3
                        probs = np.eye(n_classes)[preds]
                    
                    fold_results[model_name] = probs
                else:
                    self.logger.warning(f"      ⚠️ Missing: {model_name} Fold {fold_num}")
            
            all_folds_data.append(fold_results)
            
        return all_folds_data

    def get_full_oof_matrix(self, all_folds_data):
        """
        Gộp 5 folds lại.
        Trả về:
            full_oof_dict: Dict[model_name] -> np.ndarray (N_samples, n_classes)
            y_ordered: np.ndarray (N_samples,)
        """
        full_oof_dict = {}
        y_ordered = []

        # 1. Gộp y_true trước để lấy thứ tự chuẩn
        y_ordered = np.concatenate([f['y_true'] for f in all_folds_data])
        
        # 2. Gộp predictions cho từng model
        for model_name in self.models_to_use:
            model_preds = []
            valid_model = True
            for fold_data in all_folds_data:
                if model_name in fold_data:
                    model_preds.append(fold_data[model_name])
                else:
                    valid_model = False
                    break
            
            if valid_model and model_preds:
                # Concatenate dọc (axis 0) -> (N_total, 3)
                full_oof_dict[model_name] = np.concatenate(model_preds, axis=0)
        
        return full_oof_dict, y_ordered