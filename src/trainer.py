import optuna
import pandas as pd
import os
import json
import joblib
import gc
import torch
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from src.model_factory import ModelFactory
from src.utils import calculate_metrics

optuna.logging.set_verbosity(optuna.logging.WARNING)

class Trainer:
    def __init__(self, X_train, y_train, X_test, y_test, preprocessor, logger, config):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.preprocessor = preprocessor
        self.logger = logger
        self.config = config
        
        self.model_dir = os.path.join(config['output']['result_dir'], 'models')
        self.param_dir = os.path.join(config['output']['result_dir'], 'params')
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.param_dir, exist_ok=True)

    def objective(self, trial, model_name):
        # 1. Lấy params từ Optuna
        params = ModelFactory.get_optuna_trial(trial, model_name)
        
        # CRITICAL FIX: Inject num_cont TRƯỚC KHI khởi tạo model
        if model_name in ["TabTransformer", "FTTransformer"]:
            params['num_cont'] = self.preprocessor.num_cont_features
            proc_type = "dl"
            cv_n_jobs = 1  # BẮT BUỘC = 1 cho Deep Learning
        elif model_name in ["LogisticRegression", "SVM"]:
            proc_type = "linear"
            cv_n_jobs = -1
        else:
            proc_type = "tree"
            cv_n_jobs = -1
        
        # 2. Khởi tạo model với params đầy đủ
        model_cls = ModelFactory.get_model_class(model_name)
        
        try:
            # CRITICAL: Khởi tạo model với FULL params ngay từ đầu
            model = model_cls(**params)
            
            # DEBUG: Kiểm tra xem model có phải classifier không
            if model_name in ["TabTransformer", "FTTransformer"]:
                print(f"    [DEBUG] Model type: {type(model)}")
                print(f"    [DEBUG] Has _estimator_type: {hasattr(model, '_estimator_type')}")
                if hasattr(model, '_estimator_type'):
                    print(f"    [DEBUG] _estimator_type value: {model._estimator_type}")
                print(f"    [DEBUG] Has predict_proba: {hasattr(model, 'predict_proba')}")
                from sklearn.base import is_classifier
                print(f"    [DEBUG] is_classifier: {is_classifier(model)}")
            
            # 3. Tạo pipeline
            pipeline = Pipeline([
                ('preprocessor', self.preprocessor.get_pipeline(proc_type)),
                ('classifier', model)
            ])

            # 4. Cross Validation - Tự implement để tránh clone issue
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            
            if model_name in ["TabTransformer", "FTTransformer"]:
                # Manual CV cho DL models để tránh sklearn clone issues
                from sklearn.metrics import roc_auc_score
                scores = []
                
                for fold, (train_idx, val_idx) in enumerate(cv.split(self.X_train, self.y_train)):
                    X_train_fold = self.X_train.iloc[train_idx]
                    y_train_fold = self.y_train.iloc[train_idx]
                    X_val_fold = self.X_train.iloc[val_idx]
                    y_val_fold = self.y_train.iloc[val_idx]
                    
                    # Clone pipeline manually
                    model_fold = model_cls(**params)
                    pipeline_fold = Pipeline([
                        ('preprocessor', self.preprocessor.get_pipeline(proc_type)),
                        ('classifier', model_fold)
                    ])
                    
                    # Fit and score
                    pipeline_fold.fit(X_train_fold, y_train_fold)
                    y_pred_proba = pipeline_fold.predict_proba(X_val_fold)[:, 1]
                    score = roc_auc_score(y_val_fold, y_pred_proba)
                    scores.append(score)
                    
                    # Clean up
                    del model_fold, pipeline_fold
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                
                result = np.mean(scores)
            else:
                # Standard CV cho các models khác
                scores = cross_val_score(
                    pipeline, 
                    self.X_train, 
                    self.y_train, 
                    cv=cv, 
                    scoring='roc_auc', 
                    n_jobs=cv_n_jobs,
                    error_score='raise'
                )
                result = scores.mean()

        except Exception as e:
            # Nếu gặp lỗi OOM hoặc lỗi fits failed
            if "CUDA out of memory" in str(e) or "fits failed" in str(e):
                return 0.0
            # Log lỗi để debug
            self.logger.error(f"Trial failed with error: {str(e)}")
            raise e
        
        finally:
            # 5. DỌN DẸP BỘ NHỚ
            del model
            if 'pipeline' in locals(): 
                del pipeline
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return result

    def run_experiment(self, model_name):
        self.logger.info(f"🚀 STARTING EXPERIMENT: {model_name}")
        
        # --- BƯỚC 1: TUNING ---
        self.logger.info("   -> Tuning hyperparameters...")
        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda trial: self.objective(trial, model_name), 
            n_trials=self.config['optuna']['n_trials'],
            show_progress_bar=True,
            gc_after_trial=True
        )

        best_params = study.best_params
        best_val_auc = study.best_value
        self.logger.info(f"   -> Best Val AUC: {best_val_auc:.4f}")

        # --- BƯỚC 2: LƯU CONFIG ---
        param_file = os.path.join(self.param_dir, f"{model_name}_best_params.json")
        with open(param_file, 'w') as f:
            json.dump(best_params, f, indent=4)

        # --- BƯỚC 3: TRAIN FINAL MODEL ---
        self.logger.info("   -> Training final model...")
        
        # CRITICAL FIX: Re-construct params với đầy đủ thông tin
        final_params = {}
        
        # Copy best params từ Optuna
        for k, v in best_params.items():
            final_params[k] = v
        
        # Inject num_cont cho DL models
        if model_name in ["TabTransformer", "FTTransformer"]:
            final_params['num_cont'] = self.preprocessor.num_cont_features
            final_params['model_name'] = model_name
            proc_type = "dl"
        elif model_name in ["LogisticRegression", "SVM"]:
            proc_type = "linear"
        else:
            proc_type = "tree"
        
        # Thêm các fixed params không được tune
        if model_name == "LogisticRegression":
            final_params.setdefault('solver', 'liblinear')
            final_params.setdefault('class_weight', 'balanced')
            final_params.setdefault('random_state', 42)
        elif model_name == "SVM":
            final_params.setdefault('probability', True)
            final_params.setdefault('class_weight', 'balanced')
            final_params.setdefault('random_state', 42)
        elif model_name == "RandomForest":
            final_params.setdefault('class_weight', 'balanced')
            final_params.setdefault('n_jobs', -1)
            final_params.setdefault('random_state', 42)
        elif model_name == "XGBoost":
            final_params.setdefault('scale_pos_weight', 2.0)
            final_params.setdefault('n_jobs', -1)
            final_params.setdefault('random_state', 42)
            final_params.setdefault('eval_metric', 'logloss')
        elif model_name == "LightGBM":
            final_params.setdefault('class_weight', 'balanced')
            final_params.setdefault('n_jobs', -1)
            final_params.setdefault('random_state', 42)
            final_params.setdefault('verbose', -1)
        elif model_name == "CatBoost":
            final_params.setdefault('auto_class_weights', 'Balanced')
            final_params.setdefault('allow_writing_files', False)
            final_params.setdefault('verbose', 0)
            final_params.setdefault('random_state', 42)
        elif model_name in ["TabTransformer", "FTTransformer"]:
            final_params.setdefault('epochs', 15)
            final_params.setdefault('random_state', 42)
        
        # Khởi tạo model với full params
        model_cls = ModelFactory.get_model_class(model_name)
        model = model_cls(**final_params)

        # Tạo pipeline
        final_pipeline = Pipeline([
            ('preprocessor', self.preprocessor.get_pipeline(proc_type)),
            ('classifier', model)
        ])
        
        # Clean memory before final fit
        if torch.cuda.is_available(): 
            torch.cuda.empty_cache()
        
        final_pipeline.fit(self.X_train, self.y_train)

        # --- BƯỚC 4: LƯU MODEL ---
        model_file = os.path.join(self.model_dir, f"{model_name}.joblib")
        joblib.dump(final_pipeline, model_file)

        # --- BƯỚC 5: EVALUATE ---
        y_pred = final_pipeline.predict(self.X_test)
        y_prob = final_pipeline.predict_proba(self.X_test)[:, 1]
        
        metrics = calculate_metrics(self.y_test, y_pred, y_prob)
        metrics['Val_AUC'] = best_val_auc
        
        self.logger.info(f"   -> Results: {metrics}")
        
        # Clean up final
        del final_pipeline
        if torch.cuda.is_available(): 
            torch.cuda.empty_cache()

        return metrics