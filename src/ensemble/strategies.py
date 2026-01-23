import numpy as np
import pandas as pd
from scipy.optimize import minimize, differential_evolution
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss, f1_score, precision_recall_curve
from sklearn.preprocessing import PolynomialFeatures
from itertools import combinations
import lightgbm as lgb
import xgboost as xgb

class EnsembleStrategy:
    def __init__(self, logger, config):
        self.logger = logger
        self.config = config
        
    def calculate_diversity_metrics(self, predictions_df, y_true):
        """Tính các metrics đo diversity giữa models"""
        models = predictions_df.columns
        n_models = len(models)
        
        # 1. Correlation Matrix
        corr_matrix = predictions_df.corr()
        avg_corr = (corr_matrix.sum().sum() - n_models) / (n_models * (n_models - 1))
        
        # 2. Q-Statistic (Yule's Q)
        q_stats = []
        for m1, m2 in combinations(models, 2):
            pred1 = (predictions_df[m1] >= 0.5).astype(int)
            pred2 = (predictions_df[m2] >= 0.5).astype(int)
            
            n11 = ((pred1 == 1) & (pred2 == 1) & (y_true == 1)).sum()
            n00 = ((pred1 == 0) & (pred2 == 0) & (y_true == 0)).sum()
            n10 = ((pred1 == 1) & (pred2 == 0)).sum()
            n01 = ((pred1 == 0) & (pred2 == 1)).sum()
            
            if (n11 * n00 + n01 * n10) > 0:
                q = (n11 * n00 - n01 * n10) / (n11 * n00 + n01 * n10)
                q_stats.append(q)
        
        avg_q = np.mean(q_stats) if q_stats else 0
        
        # 3. Disagreement
        disagreements = []
        for m1, m2 in combinations(models, 2):
            pred1 = (predictions_df[m1] >= 0.5).astype(int)
            pred2 = (predictions_df[m2] >= 0.5).astype(int)
            disagreement = (pred1 != pred2).mean()
            disagreements.append(disagreement)
        
        avg_disagreement = np.mean(disagreements) if disagreements else 0
        
        diversity_metrics = {
            'avg_correlation': avg_corr,
            'avg_q_statistic': avg_q,
            'avg_disagreement': avg_disagreement,
            'correlation_matrix': corr_matrix
        }
        
        return diversity_metrics


class CalibratedEnsemble:
    """Wrapper để calibrate predictions"""
    def __init__(self, logger, method='isotonic'):
        self.logger = logger
        self.method = method
        self.calibrators = {}
        
    def fit(self, predictions_df, y_true):
        """Fit calibrator cho từng model"""
        self.logger.info(f"   [Calibration] Using {self.method} calibration...")
        
        for col in predictions_df.columns:
            if self.method == 'isotonic':
                calibrator = IsotonicRegression(out_of_bounds='clip')
            elif self.method == 'platt':
                # Platt scaling = LogisticRegression
                calibrator = LogisticRegression()
            else:
                raise ValueError(f"Unknown calibration method: {self.method}")
            
            X = predictions_df[col].values.reshape(-1, 1)
            calibrator.fit(X, y_true)
            self.calibrators[col] = calibrator
        
        return self
    
    def transform(self, predictions_df):
        """Calibrate predictions"""
        calibrated = predictions_df.copy()
        for col in predictions_df.columns:
            if col in self.calibrators:
                X = predictions_df[col].values.reshape(-1, 1)
                calibrated[col] = self.calibrators[col].predict(X)
        return calibrated


class WeightedEnsemble(EnsembleStrategy):
    """
    Weighted Ensemble với cải tiến:
    - Per-fold optimization (tránh leakage)
    - Support nhiều objective: LogLoss, AUC, F1
    - Multiple averaging methods
    """
    def __init__(self, logger, config):
        super().__init__(logger, config)
        self.fold_weights = []
        self.fold_thresholds = []  # Cho F1 optimization
        self.global_weights = None
        self.optimal_threshold = 0.5
        self.models = None
        
    def find_best_threshold_for_f1(self, y_true, y_prob):
        """Tìm threshold tối ưu cho F1-Score"""
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
        best_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
        best_f1 = f1_scores[best_idx]
        return optimal_threshold, best_f1
        
    def fit_fold(self, oof_preds, y_true, fold_id):
        """Fit weights cho 1 fold cụ thể"""
        preds_matrix = oof_preds.values
        n_models = preds_matrix.shape[1]
        
        cfg = self.config['ensemble']['weighted']
        objective = cfg.get('objective', 'neg_log_loss')
        method = cfg.get('method', 'SLSQP')
        l1_penalty = cfg.get('constraints', {}).get('l1_penalty', 0.0)
        
        # Objective function
        def loss_func(weights):
            final_pred = np.dot(preds_matrix, weights)
            final_pred = np.clip(final_pred, 1e-15, 1 - 1e-15)
            
            if objective == 'neg_log_loss':
                loss = log_loss(y_true, final_pred)
            elif objective == 'auc':
                loss = -roc_auc_score(y_true, final_pred)
            elif objective == 'brier_score':
                loss = brier_score_loss(y_true, final_pred)
            elif objective == 'f1':
                # F1 optimization với threshold tự động
                threshold, _ = self.find_best_threshold_for_f1(y_true, final_pred)
                binary_pred = (final_pred >= threshold).astype(int)
                f1 = f1_score(y_true, binary_pred, zero_division=0)
                loss = -f1  # Minimize negative F1
            else:
                loss = log_loss(y_true, final_pred)
            
            # Add L1 regularization
            loss += l1_penalty * np.abs(weights).sum()
            return loss
        
        # Constraints & Bounds
        constraints = ({'type': 'eq', 'fun': lambda w: 1 - sum(w)})
        bounds = [(0, 1)] * n_models
        initial_weights = np.array([1.0 / n_models] * n_models)
        
        # Optimization
        if method == 'SLSQP':
            result = minimize(
                loss_func, initial_weights, 
                method='SLSQP', 
                bounds=bounds, 
                constraints=constraints,
                options={'maxiter': 300}
            )
            weights = result.x
            
        elif method == 'differential_evolution':
            result = differential_evolution(
                loss_func,
                bounds=bounds,
                seed=42,
                maxiter=200,
                polish=True
            )
            weights = result.x
            weights = weights / weights.sum()  # Normalize
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Nếu optimize theo F1, tìm threshold tối ưu
        threshold = 0.5
        if objective == 'f1':
            ensemble_prob = np.dot(preds_matrix, weights)
            threshold, best_f1 = self.find_best_threshold_for_f1(y_true, ensemble_prob)
            self.logger.info(f"      Optimal threshold: {threshold:.3f} (F1={best_f1:.4f})")
        
        return weights, threshold
    
    def fit(self, all_folds_data):
        """Fit theo mode: per_fold"""
        cfg = self.config['ensemble']['weighted']
        mode = cfg.get('optimization_mode', 'per_fold')
        objective = cfg.get('objective', 'neg_log_loss')
        
        if mode == 'per_fold':
            self.logger.info(f"   [Weighted] Per-fold optimization (objective={objective})")
            
            for fold_id, fold_data in enumerate(all_folds_data):
                y_true = fold_data['y_true']
                models = self.config['ensemble']['selected_models']
                oof_df = pd.DataFrame({m: fold_data[m] for m in models if m in fold_data})
                
                weights, threshold = self.fit_fold(oof_df, y_true, fold_id)
                self.fold_weights.append(weights)
                self.fold_thresholds.append(threshold)
                
                weight_dict = dict(zip(models, np.round(weights, 4)))
                self.logger.info(f"      Fold {fold_id+1} Weights: {weight_dict}")
            
            self.models = models
            self.global_weights = np.mean(self.fold_weights, axis=0)
            self.optimal_threshold = np.mean(self.fold_thresholds)
            
            self.logger.info(f"\n   Global Weights: {dict(zip(models, np.round(self.global_weights, 4)))}")
            if objective == 'f1':
                self.logger.info(f"   Global Threshold: {self.optimal_threshold:.3f}")
            
        elif mode == 'global':
            self.logger.warning("   [Weighted] Global optimization (potential leakage!)")
            models = self.config['ensemble']['selected_models']
            
            full_oof = pd.DataFrame({
                m: np.concatenate([f[m] for f in all_folds_data]) 
                for m in models if m in all_folds_data[0]
            })
            full_y = np.concatenate([f['y_true'] for f in all_folds_data])
            
            weights, threshold = self.fit_fold(full_oof, full_y, -1)
            self.global_weights = weights
            self.optimal_threshold = threshold
            self.models = models
            
            weight_dict = dict(zip(models, np.round(self.global_weights, 4)))
            self.logger.info(f"      Global Weights: {weight_dict}")
        
        return self
    
    def predict(self, test_preds_df, averaging='arithmetic'):
        """Predict với nhiều averaging methods"""
        matrix = test_preds_df[self.models].values
        
        if averaging == 'arithmetic':
            return np.dot(matrix, self.global_weights)
        elif averaging == 'geometric':
            weighted_log = np.dot(np.log(matrix + 1e-15), self.global_weights)
            return np.exp(weighted_log)
        elif averaging == 'harmonic':
            weighted_inv = np.dot(1.0 / (matrix + 1e-15), self.global_weights)
            return 1.0 / weighted_inv
        elif averaging == 'rank':
            ranks = np.apply_along_axis(rankdata, 0, matrix)
            ranks_norm = ranks / len(matrix)
            return np.dot(ranks_norm, self.global_weights)
        else:
            return np.dot(matrix, self.global_weights)


class StackingEnsemble(EnsembleStrategy):
    """
    Stacking với feature engineering
    """
    def __init__(self, logger, config):
        super().__init__(logger, config)
        self.meta_models = []
        self.feature_names = None
        
    def engineer_features(self, predictions_df):
        """Tạo features từ predictions của base models"""
        cfg = self.config['ensemble']['stacking']['feature_engineering']
        
        if not cfg.get('use_predictions', True):
            return predictions_df
        
        features = predictions_df.copy()
        preds_array = predictions_df.values
        
        # Statistics
        if 'mean' in cfg.get('add_features', []):
            features['pred_mean'] = preds_array.mean(axis=1)
        if 'std' in cfg.get('add_features', []):
            features['pred_std'] = preds_array.std(axis=1)
        if 'min' in cfg.get('add_features', []):
            features['pred_min'] = preds_array.min(axis=1)
        if 'max' in cfg.get('add_features', []):
            features['pred_max'] = preds_array.max(axis=1)
        if 'median' in cfg.get('add_features', []):
            features['pred_median'] = np.median(preds_array, axis=1)
        
        # Pairwise interactions
        cols = predictions_df.columns
        if 'pairwise_product' in cfg.get('add_features', []):
            for i, c1 in enumerate(cols):
                for c2 in cols[i+1:]:
                    features[f'{c1}_x_{c2}'] = predictions_df[c1] * predictions_df[c2]
        
        if 'pairwise_difference' in cfg.get('add_features', []):
            for i, c1 in enumerate(cols):
                for c2 in cols[i+1:]:
                    features[f'{c1}_diff_{c2}'] = np.abs(predictions_df[c1] - predictions_df[c2])
        
        # Rankings
        if 'rank' in cfg.get('add_features', []):
            for col in cols:
                features[f'{col}_rank'] = rankdata(predictions_df[col])
        
        return features
    
    def fit(self, all_folds_data):
        """Fit meta-learners using OOF predictions"""
        cfg = self.config['ensemble']['stacking']
        
        # Gộp toàn bộ OOF data
        models = self.config['ensemble']['selected_models']
        full_oof = pd.DataFrame({
            m: np.concatenate([f[m] for f in all_folds_data if m in f]) 
            for m in models
        })
        full_y = np.concatenate([f['y_true'] for f in all_folds_data])
        
        # Feature engineering
        X_meta = self.engineer_features(full_oof)
        
        self.logger.info(f"   [Stacking] Meta features shape: {X_meta.shape}")
        
        # Train các meta-learners
        for meta_cfg in cfg['meta_learners']['layer1']:
            name = meta_cfg['name']
            params = meta_cfg.get('params', {})
            
            self.logger.info(f"   [Stacking] Training {name}...")
            
            if name == 'LogisticRegression':
                model = LogisticRegression(**params)
            elif name == 'LightGBM':
                model = lgb.LGBMClassifier(**params, verbose=-1)
            elif name == 'XGBoost':
                model = xgb.XGBClassifier(**params, verbosity=0)
            else:
                raise ValueError(f"Unknown meta-learner: {name}")
            
            model.fit(X_meta, full_y)
            self.meta_models.append((name, model))
            
            # Log feature importance nếu có
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                top_idx = np.argsort(importances)[-5:]
                top_features = X_meta.columns[top_idx]
                self.logger.info(f"      Top 5 features: {list(top_features)}")
        
        self.feature_names = X_meta.columns
        return self
    
    def predict(self, test_preds_df):
        """Ensemble predictions từ nhiều meta-learners"""
        X_meta = self.engineer_features(test_preds_df)
        X_meta = X_meta[self.feature_names]
        
        predictions = []
        for name, model in self.meta_models:
            if hasattr(model, 'predict_proba'):
                pred = model.predict_proba(X_meta)[:, 1]
            else:
                pred = model.predict(X_meta)
            predictions.append(pred)
        
        return np.mean(predictions, axis=0)


class GreedyEnsembleSelector(EnsembleStrategy):
    """Greedy forward selection"""
    def __init__(self, logger, config):
        super().__init__(logger, config)
        self.selected_models = []
        
    def select(self, all_folds_data, metric='auc'):
        """Greedy selection dựa trên metric"""
        cfg = self.config['ensemble']['model_selection']['greedy_selection']
        max_models = cfg.get('max_models', 5)
        
        available_models = [k for k in all_folds_data[0].keys() if k != 'y_true']
        
        full_preds = pd.DataFrame({
            m: np.concatenate([f[m] for f in all_folds_data if m in f]) 
            for m in available_models
        })
        full_y = np.concatenate([f['y_true'] for f in all_folds_data])
        
        # Start with best single model
        best_score = -np.inf
        best_model = None
        
        for model in available_models:
            score = roc_auc_score(full_y, full_preds[model])
            if score > best_score:
                best_score = score
                best_model = model
        
        self.selected_models = [best_model]
        self.logger.info(f"   [Greedy] Starting with {best_model} (AUC: {best_score:.4f})")
        
        remaining = [m for m in available_models if m != best_model]
        
        for _ in range(max_models - 1):
            if not remaining:
                break
            
            best_addition = None
            best_addition_score = best_score
            
            for candidate in remaining:
                current_models = self.selected_models + [candidate]
                ensemble_pred = full_preds[current_models].mean(axis=1)
                score = roc_auc_score(full_y, ensemble_pred)
                
                if score > best_addition_score:
                    best_addition_score = score
                    best_addition = candidate
            
            if best_addition:
                self.selected_models.append(best_addition)
                remaining.remove(best_addition)
                best_score = best_addition_score
                self.logger.info(f"   [Greedy] Added {best_addition} -> AUC: {best_score:.4f}")
            else:
                break
        
        self.logger.info(f"   [Greedy] Final selection: {self.selected_models}")
        return self.selected_models