# import xgboost as xgb
# import lightgbm as lgb
# import catboost as cb
# from sklearn.linear_model import LogisticRegression
# from sklearn.svm import SVC
# from sklearn.ensemble import RandomForestClassifier
# from src.dl_wrappers import PyTorchTabularWrapper

# class ModelFactory:
#     @staticmethod
#     def get_model_class(model_name):
#         if model_name == "LogisticRegression": return LogisticRegression
#         if model_name == "SVM": return SVC
#         if model_name == "RandomForest": return RandomForestClassifier
#         if model_name == "XGBoost": return xgb.XGBClassifier
#         if model_name == "LightGBM": return lgb.LGBMClassifier
#         if model_name == "CatBoost": return cb.CatBoostClassifier
#         if model_name in ["TabTransformer", "FTTransformer"]: return PyTorchTabularWrapper
#         raise ValueError(f"Unknown model: {model_name}")

#     @staticmethod
#     def get_optuna_trial(trial, model_name):
#         if model_name == "LogisticRegression":
#             return {
#                 'C': trial.suggest_float('C', 1e-4, 10.0, log=True),
#                 'solver': 'liblinear', 'class_weight': 'balanced', 'random_state': 42
#             }
        
#         if model_name == "SVM":
#             return {
#                 'C': trial.suggest_float('C', 0.1, 100.0, log=True),
#                 'kernel': trial.suggest_categorical('kernel', ['linear', 'rbf']),
#                 'gamma': trial.suggest_categorical('gamma', ['scale', 'auto']),
#                 'probability': True, 'class_weight': 'balanced', 'random_state': 42
#             }

#         if model_name == "RandomForest":
#             return {
#                 'n_estimators': trial.suggest_int('n_estimators', 100, 300),
#                 'max_depth': trial.suggest_int('max_depth', 5, 20),
#                 'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
#                 'class_weight': 'balanced', 'n_jobs': -1, 'random_state': 42
#             }

#         if model_name == "XGBoost":
#             return {
#                 'n_estimators': trial.suggest_int('n_estimators', 100, 500),
#                 'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
#                 'max_depth': trial.suggest_int('max_depth', 3, 8),
#                 'subsample': trial.suggest_float('subsample', 0.6, 1.0),
#                 'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
#                 'scale_pos_weight': 2.0, 'n_jobs': -1, 'random_state': 42, 'eval_metric': 'logloss'
#             }

#         if model_name == "LightGBM":
#             return {
#                 'n_estimators': trial.suggest_int('n_estimators', 100, 500),
#                 'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
#                 'num_leaves': trial.suggest_int('num_leaves', 20, 100),
#                 'class_weight': 'balanced', 'n_jobs': -1, 'random_state': 42, 'verbose': -1
#             }

#         if model_name == "CatBoost":
#             return {
#                 'iterations': trial.suggest_int('iterations', 100, 500),
#                 'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
#                 'depth': trial.suggest_int('depth', 4, 8),
#                 'auto_class_weights': 'Balanced', 'allow_writing_files': False, 'verbose': 0, 'random_state': 42
#             }
        
#         # [FIX] GIẢM TẢI CHO DEEP LEARNING
#         if model_name in ["TabTransformer", "FTTransformer"]:
#             return {
#                 'model_name': model_name,
#                 'dim': trial.suggest_categorical('dim', [32, 64]), # Bỏ 128
#                 'depth': trial.suggest_int('depth', 1, 3),         # Giảm depth tối đa 3
#                 'heads': 4,                                        # Cố định heads
#                 'learning_rate': trial.suggest_float('learning_rate', 1e-4, 5e-4, log=True),
#                 'batch_size': trial.suggest_categorical('batch_size', [64, 128]), # Bỏ 256, 512
#                 'epochs': 15,
#                 'attn_dropout': trial.suggest_float('attn_dropout', 0.0, 0.3),
#                 'ff_dropout': trial.suggest_float('ff_dropout', 0.0, 0.3),
#                 'random_state': 42
#             }
            
#         return {}


import xgboost as xgb
import lightgbm as lgb
import catboost as cb
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from src.dl_wrappers import PyTorchTabularWrapper

class ModelFactory:
    @staticmethod
    def get_model_class(model_name):
        if model_name == "LogisticRegression": return LogisticRegression
        if model_name == "SVM": return SVC
        if model_name == "RandomForest": return RandomForestClassifier
        if model_name == "XGBoost": return xgb.XGBClassifier
        if model_name == "LightGBM": return lgb.LGBMClassifier
        if model_name == "CatBoost": return cb.CatBoostClassifier
        if model_name in ["TabTransformer", "FTTransformer"]: return PyTorchTabularWrapper
        raise ValueError(f"Unknown model: {model_name}")

    @staticmethod
    def get_optuna_trial(trial, model_name):
        if model_name == "LogisticRegression":
            return {
                'C': trial.suggest_float('C', 1e-4, 10.0, log=True),
                'solver': 'liblinear', 'class_weight': 'balanced', 'random_state': 42
            }
        
        if model_name == "SVM":
            return {
                'C': trial.suggest_float('C', 0.1, 100.0, log=True),
                'kernel': trial.suggest_categorical('kernel', ['linear', 'rbf']),
                'gamma': trial.suggest_categorical('gamma', ['scale', 'auto']),
                'probability': True, 'class_weight': 'balanced', 'random_state': 42
            }

        if model_name == "RandomForest":
            return {
                'n_estimators': trial.suggest_int('n_estimators', 100, 300),
                'max_depth': trial.suggest_int('max_depth', 5, 20),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
                'class_weight': 'balanced', 'n_jobs': -1, 'random_state': 42
            }

        if model_name == "XGBoost":
            return {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
                'max_depth': trial.suggest_int('max_depth', 3, 8),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'scale_pos_weight': 2.0, 'n_jobs': -1, 'random_state': 42, 'eval_metric': 'logloss'
            }

        if model_name == "LightGBM":
            return {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
                'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                'class_weight': 'balanced', 'n_jobs': -1, 'random_state': 42, 'verbose': -1
            }

        if model_name == "CatBoost":
            return {
                'iterations': trial.suggest_int('iterations', 100, 500),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
                'depth': trial.suggest_int('depth', 4, 8),
                'auto_class_weights': 'Balanced', 'allow_writing_files': False, 'verbose': 0, 'random_state': 42
            }
        
        # ✅ OPTIMIZED: Giảm epochs, thêm early stopping, GPU support
        if model_name in ["TabTransformer", "FTTransformer"]:
            return {
                'model_name': model_name,
                'dim': trial.suggest_categorical('dim', [32, 64]),
                'depth': trial.suggest_int('depth', 1, 3),
                'heads': 4,
                'learning_rate': trial.suggest_float('learning_rate', 1e-4, 5e-4, log=True),
                'batch_size': trial.suggest_categorical('batch_size', [128, 256]),  # ← Tăng batch size cho GPU
                'epochs': 30,  # ← Giảm xuống, vì có early stopping
                'attn_dropout': trial.suggest_float('attn_dropout', 0.0, 0.3),
                'ff_dropout': trial.suggest_float('ff_dropout', 0.0, 0.3),
                'early_stopping_patience': 5,  # ← NEW: Dừng sớm nếu không cải thiện
                'use_scheduler': True,         # ← NEW: Tự động giảm learning rate
                'device': None,                # ← Auto-detect GPU
                'random_state': 42
            }
            
        return {}