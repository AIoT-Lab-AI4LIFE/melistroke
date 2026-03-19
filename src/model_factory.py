import xgboost as xgb
import lightgbm as lgb
import catboost as cb
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from src.dl_wrappers import PyTorchTabularWrapper
from functools import partial 

class ModelFactory:

    @staticmethod
    def get_model(model_name, dl_config=None):
        """
        - Với DL: Trả về Instance.
        - Với ML: Trả về 'Configured Class' (đã gắn sẵn tham số cố định).
        """
        # --- DEEP LEARNING MODELS ---
        if model_name in ["StrokeFormer", "TabTransformer", "FTTransformer", "MLP"]:
            common = dl_config['train_settings']
            spec = dl_config[model_name]

            if model_name == "MLP":
                return PyTorchTabularWrapper(
                    model_name=model_name,
                    batch_size=common['batch_size'],
                    epochs=common['epochs'],
                    early_stopping_patience=common['early_stopping_patience'],
                    val_split_ratio=common['val_split_ratio'],
                    dim=spec.get('dim', 32),
                    hidden_dims=spec.get('hidden_dims', [256, 128]),
                    learning_rate=spec['learning_rate'],
                    ff_dropout=spec.get('ff_dropout', 0.1)
                )

            return PyTorchTabularWrapper(
                model_name=model_name,
                batch_size=common['batch_size'],
                epochs=common['epochs'],
                early_stopping_patience=common['early_stopping_patience'],
                val_split_ratio=common['val_split_ratio'],
                dim=spec['dim'],
                depth=spec['depth'],
                heads=spec['heads'],
                learning_rate=spec['learning_rate'],
                attn_dropout=spec.get('attn_dropout', 0.1),
                ff_dropout=spec.get('ff_dropout', 0.1),
                pretrain_path=spec.get('pretrain_path', None),
                freeze_transformer=spec.get('freeze_transformer', False)
            )

        # --- MACHINE LEARNING MODELS (SỬ DỤNG PARTIAL) ---
        # Tại đây ta gắn cứng các tham số bắt buộc (như probability=True cho SVM)
        # Trainer chỉ cần gọi model_cls(**optuna_params) là xong.
        
        if model_name == "XGBoost": 
            return partial(xgb.XGBClassifier, n_jobs=8, scale_pos_weight=2.0, eval_metric='logloss', random_state=42)
        
        if model_name == "LightGBM": 
            return partial(lgb.LGBMClassifier, n_jobs=8, class_weight='balanced', verbose=-1, random_state=42)
        
        if model_name == "CatBoost": 
            return partial(cb.CatBoostClassifier, allow_writing_files=False, verbose=0, auto_class_weights='Balanced', random_state=42)
        
        if model_name == "RandomForest": 
            return partial(RandomForestClassifier, n_jobs=8, class_weight='balanced', random_state=42)
        
        if model_name == "LogisticRegression": 
            return partial(LogisticRegression, solver='liblinear', class_weight='balanced', random_state=42)
        
        if model_name == "SVM": 
            # ✅ FIX LỖI TẠI ĐÂY: Luôn bật probability=True
            return partial(SVC, probability=True, class_weight='balanced', random_state=42)
        
        raise ValueError(f"Unknown model: {model_name}")
    
    @staticmethod
    def get_ml_space(trial, model_name):
        """
        Chỉ chứa các tham số cần Tuning (Search Space).
        Các tham số cố định đã được chuyển lên get_model.
        """
        if model_name == "LogisticRegression":
            return {
                'C': trial.suggest_float('C', 1e-4, 10.0, log=True)
            }
        
        if model_name == "SVM":
            return {
                'C': trial.suggest_float('C', 0.1, 100.0, log=True),
                'kernel': trial.suggest_categorical('kernel', ['linear', 'rbf']),
                'gamma': trial.suggest_categorical('gamma', ['scale', 'auto'])
            }

        if model_name == "RandomForest":
            return {
                'n_estimators': trial.suggest_int('n_estimators', 100, 300),
                'max_depth': trial.suggest_int('max_depth', 5, 20),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 10)
            }

        if model_name == "XGBoost":
            return {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
                'max_depth': trial.suggest_int('max_depth', 3, 8),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0)
            }

        if model_name == "LightGBM":
            return {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
                'num_leaves': trial.suggest_int('num_leaves', 20, 100)
            }

        if model_name == "CatBoost":
            return {
                'iterations': trial.suggest_int('iterations', 100, 500),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
                'depth': trial.suggest_int('depth', 4, 8)
            }
            
        return {}
