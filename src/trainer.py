import optuna
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from src.model_factory import ModelFactory
from src.utils import calculate_metrics

optuna.logging.set_verbosity(optuna.logging.WARNING)

class Trainer:
    def __init__(self, X_pool, y_pool, X_test, y_test, preprocessor, logger, config):
        self.X_pool = X_pool
        self.y_pool = y_pool
        self.X_test = X_test
        self.y_test = y_test
        self.prep = preprocessor
        self.log = logger
        self.cfg = config
        
        self.model_dir = os.path.join(config['output']['result_dir'], 'models')
        os.makedirs(self.model_dir, exist_ok=True)

    def _run_ml(self, model_name):
        self.log.info(f"   [ML] Tuning {model_name} with Optuna (Target: F1-Score)...")
        
        def objective(trial):
            # Lấy không gian tham số (chỉ gồm các biến cần tune)
            params = ModelFactory.get_ml_space(trial, model_name)
            
            # Lấy 'Partial Class' đã có sẵn default params (probability=True...)
            model_cls = ModelFactory.get_model(model_name)
            model = model_cls(**params) # Gộp default + tuned params
            
            proc_type = "linear" if model_name in ["SVM", "LogisticRegression"] else "tree"
            pipe = Pipeline([
                ('prep', self.prep.get_pipeline(proc_type)),
                ('clf', model)
            ])
            
            cv = StratifiedKFold(n_splits=self.cfg['ml_tuning']['cv_inner'], shuffle=True, random_state=42)
            try:
                # --- SỬA: Tune theo F1 ---
                score = cross_val_score(pipe, self.X_pool, self.y_pool, cv=cv, scoring='f1_macro', n_jobs=8).mean()
            except Exception as e:
                score = 0.0
            return score

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=self.cfg['ml_tuning']['n_trials'], show_progress_bar=True)
        
        best_params = study.best_params
        self.log.info(f"   -> Best Params: {best_params}")
        
        # Init Final Model (Cũng dùng partial class để đảm bảo có probability=True)
        model_cls = ModelFactory.get_model(model_name)
        final_model = model_cls(**best_params)
        
        return final_model, ("linear" if model_name in ["SVM", "LogisticRegression"] else "tree")

    def _run_dl(self, model_name):
        self.log.info(f"   [DL] Running {model_name} with Fixed Params...")
        model = ModelFactory.get_model(model_name, self.cfg['dl_params'])
        model.num_cont = self.prep.num_cont_features
        return model, "dl"

    def train_and_eval(self, model_name, fold_id):
        if model_name in ["StrokeFormer", "TabTransformer", "FTTransformer"]:
            model, proc_type = self._run_dl(model_name)
        else:
            model, proc_type = self._run_ml(model_name)
            
        pipeline = Pipeline([
            ('prep', self.prep.get_pipeline(proc_type)),
            ('clf', model)
        ])
        
        pipeline.fit(self.X_pool, self.y_pool)
        
        y_pred = pipeline.predict(self.X_test)
        
        # SVM giờ đã có predict_proba nhờ partial(probability=True)
        if hasattr(pipeline, "predict_proba"):
            # Lấy toàn bộ ma trận xác suất (N_samples, 3) cho metric Multiclass AUC
            y_prob = pipeline.predict_proba(self.X_test)
        else:
            # Fallback (ít khi xảy ra vì đã config probability=True)
            # Tạo dummy proba one-hot
            y_prob = np.eye(len(np.unique(self.y_pool)))[y_pred]
        
        metrics = calculate_metrics(self.y_test, y_pred, y_prob)
        
        # Log metrics 
        log_msg = f"   -> Fold {fold_id} Results: "
        log_msg += ", ".join([f"{k}={v:.4f}" for k, v in metrics.items()])
        self.log.info(log_msg)

        fold_model_path = os.path.join(self.model_dir, f"{model_name}_fold{fold_id}.joblib")
        joblib.dump(pipeline, fold_model_path)
        
        # Lưu đè file chính (để run_analysis.py đọc được file mới nhất)
        main_model_path = os.path.join(self.model_dir, f"{model_name}.joblib")
        joblib.dump(pipeline, main_model_path)
        
        self.log.info(f"   -> Saved model to: {main_model_path}")
        
        return metrics