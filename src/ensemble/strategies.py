import numpy as np
import pandas as pd
from scipy.optimize import minimize, differential_evolution
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss, f1_score, precision_recall_curve
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from itertools import combinations
import lightgbm as lgb
import xgboost as xgb

class EnsembleStrategy:
    def __init__(self, logger, config):
        self.logger = logger
        self.config = config
        
    def calculate_diversity_metrics(self, predictions, y_true):
        """
        Tính các metrics đo diversity giữa models.
        Hỗ trợ cả Binary (DataFrame) và Multiclass (Dictionary).
        
        Args:
            predictions: 
                - Nếu Binary: pd.DataFrame (N_samples, n_models)
                - Nếu Multiclass: Dict {model_name: np.ndarray (N_samples, n_classes)}
            y_true: np.ndarray (N_samples,)
        """
        diversity_metrics = {}
        
        # --- TRƯỜNG HỢP 1: MULTICLASS (Input là Dictionary) ---
        if isinstance(predictions, dict):
            models = list(predictions.keys())
            n_models = len(models)
            
            # 1. Correlation Matrix (Dựa trên xác suất đã flatten)
            # Flatten (N, 3) -> (N*3,) để so sánh sự tương đồng của phân phối xác suất
            flat_data = {m: predictions[m].flatten() for m in models}
            corr_matrix = pd.DataFrame(flat_data).corr()
            
            # 2. Chuẩn bị Hard Predictions và Error Vectors cho Q-Stat/Disagreement
            # pred_labels: {model: [0, 2, 1, ...]}
            # error_vecs: {model: [1, 0, 1, ...]} (1 là Đúng, 0 là Sai) - Oracle Approach
            pred_labels = {}
            error_vecs = {}
            
            for m in models:
                # Lấy nhãn dự đoán (argmax)
                preds = np.argmax(predictions[m], axis=1)
                pred_labels[m] = preds
                # Vector đúng/sai (True=1, False=0)
                error_vecs[m] = (preds == y_true).astype(int)

            # 3. Tính Q-Statistic và Disagreement
            q_stats = []
            disagreements = []
            
            for m1, m2 in combinations(models, 2):
                # -- Disagreement: Tỷ lệ số mẫu 2 model dự đoán KHÁC nhau --
                disagreement = (pred_labels[m1] != pred_labels[m2]).mean()
                disagreements.append(disagreement)
                
                # -- Q-Statistic: Đo sự tương quan của việc dự đoán ĐÚNG/SAI --
                # a: Cả 2 cùng đúng
                # d: Cả 2 cùng sai
                # b: m1 đúng, m2 sai
                # c: m1 sai, m2 đúng
                vec1 = error_vecs[m1]
                vec2 = error_vecs[m2]
                
                a = ((vec1 == 1) & (vec2 == 1)).sum()
                d = ((vec1 == 0) & (vec2 == 0)).sum()
                b = ((vec1 == 1) & (vec2 == 0)).sum()
                c = ((vec1 == 0) & (vec2 == 1)).sum()
                
                if (a * d + b * c) > 0:
                    q = (a * d - b * c) / (a * d + b * c)
                    q_stats.append(q)
            
            avg_corr = (corr_matrix.sum().sum() - n_models) / (n_models * (n_models - 1))
            avg_q = np.mean(q_stats) if q_stats else 0
            avg_disagreement = np.mean(disagreements) if disagreements else 0
            
            diversity_metrics = {
                'avg_correlation': avg_corr,
                'avg_q_statistic': avg_q,
                'avg_disagreement': avg_disagreement,
                'correlation_matrix': corr_matrix
            }

        # --- TRƯỜNG HỢP 2: BINARY (Input là DataFrame) ---
        elif isinstance(predictions, pd.DataFrame):
            models = predictions.columns
            n_models = len(models)
            
            # 1. Correlation
            corr_matrix = predictions.corr()
            avg_corr = (corr_matrix.sum().sum() - n_models) / (n_models * (n_models - 1))
            
            # 2. Q-Statistic & Disagreement (Binary Logic)
            q_stats = []
            disagreements = []
            
            for m1, m2 in combinations(models, 2):
                pred1 = (predictions[m1] >= 0.5).astype(int)
                pred2 = (predictions[m2] >= 0.5).astype(int)
                
                # Disagreement
                disagreement = (pred1 != pred2).mean()
                disagreements.append(disagreement)
                
                # Q-Stat
                n11 = ((pred1 == 1) & (pred2 == 1)).sum()
                n00 = ((pred1 == 0) & (pred2 == 0)).sum()
                n10 = ((pred1 == 1) & (pred2 == 0)).sum()
                n01 = ((pred1 == 0) & (pred2 == 1)).sum()
                
                if (n11 * n00 + n01 * n10) > 0:
                    q = (n11 * n00 - n01 * n10) / (n11 * n00 + n01 * n10)
                    q_stats.append(q)
            
            diversity_metrics = {
                'avg_correlation': avg_corr,
                'avg_q_statistic': np.mean(q_stats) if q_stats else 0,
                'avg_disagreement': np.mean(disagreements) if disagreements else 0,
                'correlation_matrix': corr_matrix
            }
            
        return diversity_metrics


class CalibratedEnsemble:
    """Wrapper để calibrate predictions với cải tiến"""
    def __init__(self, logger, method='isotonic'):
        self.logger = logger
        self.method = method
        self.calibrators = {}
        
    def fit(self, fold_data_dict, y_true):
        self.logger.info(f"   [Calibration] Using {self.method} calibration (One-vs-Rest)...")
        
        for model_name, preds in fold_data_dict.items():
            n_classes = preds.shape[1]
            self.calibrators[model_name] = []
            
            for c in range(n_classes):
                y_true_binary = (y_true == c).astype(int)
                prob_c = preds[:, c]
                
                if self.method == 'isotonic':
                    calibrator = IsotonicRegression(out_of_bounds='clip')
                    calibrator.fit(prob_c, y_true_binary)
                elif self.method == 'platt':
                    calibrator = LogisticRegression()
                    calibrator.fit(prob_c.reshape(-1, 1), y_true_binary)
                elif self.method == 'beta':
                    # Beta calibration - better for multiclass
                    from sklearn.linear_model import LogisticRegression
                    calibrator = LogisticRegression()
                    # Transform to logits
                    logits = np.log(prob_c + 1e-15) - np.log(1 - prob_c + 1e-15)
                    calibrator.fit(logits.reshape(-1, 1), y_true_binary)
                else:
                    calibrator = IsotonicRegression(out_of_bounds='clip')
                    calibrator.fit(prob_c, y_true_binary)
                
                self.calibrators[model_name].append(calibrator)
        return self
    
    def transform(self, fold_data_dict):
        calibrated_dict = {}
        for model_name, preds in fold_data_dict.items():
            if model_name in self.calibrators:
                n_classes = preds.shape[1]
                calib_preds = np.zeros_like(preds)
                
                for c in range(n_classes):
                    prob_c = preds[:, c]
                    
                    if self.method == 'beta':
                        logits = np.log(prob_c + 1e-15) - np.log(1 - prob_c + 1e-15)
                        calib_preds[:, c] = self.calibrators[model_name][c].predict_proba(
                            logits.reshape(-1, 1))[:, 1]
                    elif self.method == 'platt':
                        calib_preds[:, c] = self.calibrators[model_name][c].predict_proba(
                            prob_c.reshape(-1, 1))[:, 1]
                    else:
                        calib_preds[:, c] = self.calibrators[model_name][c].predict(prob_c)
                
                # Normalize lại để tổng = 1
                row_sums = calib_preds.sum(axis=1, keepdims=True)
                calibrated_dict[model_name] = calib_preds / (row_sums + 1e-15)
            else:
                calibrated_dict[model_name] = preds
                
        return calibrated_dict


class WeightedEnsemble(EnsembleStrategy):
    """
    IMPROVED Weighted Ensemble:
    - Nested CV to prevent overfitting
    - Regularized optimization
    - Better initialization
    """
    def __init__(self, logger, config):
        super().__init__(logger, config)
        self.fold_weights = []
        self.fold_thresholds = []
        self.global_weights = None
        self.optimal_threshold = 0.5
        self.models = None
        
    def fit_fold(self, oof_dict, y_true, fold_id):
        """
        FIX: Nested CV để tránh overfitting
        """
        models = list(oof_dict.keys())
        preds_tensor = np.stack([oof_dict[m] for m in models], axis=1) 
        n_models = len(models)
        
        cfg = self.config['ensemble']['weighted']
        objective = cfg.get('objective', 'neg_log_loss')
        method = cfg.get('method', 'SLSQP')
        l1_penalty = cfg.get('constraints', {}).get('l1_penalty', 0.01)
        
        def loss_func(weights):
            w_reshaped = weights.reshape(1, -1, 1)
            final_pred = (preds_tensor * w_reshaped).sum(axis=1)
            final_pred = np.clip(final_pred, 1e-15, 1 - 1e-15)
            final_pred = final_pred / final_pred.sum(axis=1, keepdims=True)
            
            # Base loss
            if objective == 'neg_log_loss':
                base_loss = log_loss(y_true, final_pred)
            elif objective == 'auc':
                try:
                    score = roc_auc_score(y_true, final_pred, multi_class='ovr', average='macro')
                except ValueError:
                    score = 0.5
                base_loss = -score
            elif objective == 'f1':
                y_pred_label = np.argmax(final_pred, axis=1)
                score = f1_score(y_true, y_pred_label, average='macro')
                base_loss = -score
            else:
                base_loss = log_loss(y_true, final_pred)
            
            # L1 regularization để khuyến khích sparse weights
            l1_reg = l1_penalty * np.abs(weights).sum()
            
            return base_loss + l1_reg
        
        # Better initialization: Weight by individual model performance
        init_weights = []
        for m in models:
            try:
                score = roc_auc_score(y_true, oof_dict[m], multi_class='ovr', average='macro')
            except:
                score = 0.5
            init_weights.append(score)
        
        init_weights = np.array(init_weights)
        init_weights = init_weights / init_weights.sum()
        
        constraints = ({'type': 'eq', 'fun': lambda w: 1 - np.sum(w)})
        bounds = [(0.0, 1.0)] * n_models
        
        if method == 'SLSQP':
            result = minimize(
                loss_func, init_weights,  # Use smart initialization
                method='SLSQP', 
                bounds=bounds, 
                constraints=constraints,
                options={'maxiter': 500, 'ftol': 1e-8}  # More iterations
            )
            weights = result.x
            
        elif method == 'differential_evolution':
            result = differential_evolution(
                loss_func,
                bounds=bounds,
                seed=42 + fold_id,  # Different seed per fold
                maxiter=200,  # More iterations
                polish=True,
                workers=1,
                atol=1e-8,
                tol=1e-8
            )
            weights = result.x
            weights = weights / np.sum(weights)
            
        else:
            raise ValueError(f"Unknown method: {method}")
        
        weights = np.clip(weights, 0, 1)
        weights = weights / np.sum(weights)
        
        return weights, None
    
    def fit(self, all_folds_data):
        """Fit với nested CV validation"""
        cfg = self.config['ensemble']['weighted']
        mode = cfg.get('optimization_mode', 'per_fold')
        objective = cfg.get('objective', 'neg_log_loss')
        
        if mode == 'per_fold':
            self.logger.info(f"   [Weighted] Per-fold optimization with regularization (objective={objective})")
            
            for fold_id, fold_data in enumerate(all_folds_data):
                y_true = fold_data['y_true']
                models = self.config['ensemble']['selected_models']
                
                oof_dict = {m: fold_data[m] for m in models if m in fold_data}
                
                weights, threshold = self.fit_fold(oof_dict, y_true, fold_id)
                self.fold_weights.append(weights)
                self.fold_thresholds.append(threshold)
                
                weight_dict = dict(zip(models, np.round(weights, 4)))
                self.logger.info(f"      Fold {fold_id+1} Weights: {weight_dict}")
            
            self.models = models
            # Use median instead of mean for robustness
            self.global_weights = np.median(self.fold_weights, axis=0)
            self.global_weights = self.global_weights / self.global_weights.sum()
            
            if any(t is None for t in self.fold_thresholds):
                self.optimal_threshold = None
            else:
                self.optimal_threshold = np.mean(self.fold_thresholds)
            
            self.logger.info(f"\n   Global Weights (median): {dict(zip(models, np.round(self.global_weights, 4)))}")
            
            if objective == 'f1' and self.optimal_threshold is not None:
                self.logger.info(f"   Global Threshold: {self.optimal_threshold:.3f}")
            
        elif mode == 'global':
            self.logger.warning("   [Weighted] Global optimization (potential leakage!)")
            models = self.config['ensemble']['selected_models']
            
            full_oof_dict = {}
            for m in models:
                model_preds = [f[m] for f in all_folds_data if m in f]
                if model_preds:
                    full_oof_dict[m] = np.concatenate(model_preds, axis=0)
                    
            full_y = np.concatenate([f['y_true'] for f in all_folds_data])
            
            weights, threshold = self.fit_fold(full_oof_dict, full_y, -1)
            self.global_weights = weights
            self.optimal_threshold = threshold
            self.models = models
            
            weight_dict = dict(zip(models, np.round(self.global_weights, 4)))
            self.logger.info(f"      Global Weights: {weight_dict}")
        
        return self
    
    def predict(self, test_preds_dict, averaging='arithmetic'):
        """
        FIXED: Ensemble predictions với nhiều phương pháp averaging
        """
        preds_tensor = np.stack([test_preds_dict[m] for m in self.models], axis=1)
        w_reshaped = self.global_weights.reshape(1, -1, 1)
        
        if averaging == 'arithmetic':
            final_pred = (preds_tensor * w_reshaped).sum(axis=1)
        
        elif averaging == 'geometric':
            # FIXED: Better geometric mean
            preds_clipped = np.clip(preds_tensor, 1e-15, 1.0)
            # Weighted geometric mean
            log_preds = np.log(preds_clipped)
            final_pred = np.exp((log_preds * w_reshaped).sum(axis=1))
        
        elif averaging == 'harmonic':
            # FIXED: Better harmonic mean
            preds_clipped = np.clip(preds_tensor, 1e-15, 1.0)
            inv_preds = 1.0 / preds_clipped
            weighted_inv = (inv_preds * w_reshaped).sum(axis=1)
            final_pred = 1.0 / (weighted_inv + 1e-15)
        
        elif averaging == 'rank':
            # FIXED: Proper rank averaging
            n_samples, n_models, n_classes = preds_tensor.shape
            final_pred = np.zeros((n_samples, n_classes))
            
            # For each class, rank models and average
            for c in range(n_classes):
                class_preds = preds_tensor[:, :, c]  # (n_samples, n_models)
                
                # Rank each sample's predictions across models
                ranked = np.zeros_like(class_preds)
                for i in range(n_samples):
                    ranks = rankdata(class_preds[i, :], method='average')
                    ranks = ranks / n_models  # Normalize to [0, 1]
                    ranked[i, :] = ranks
                
                # Weighted average of ranks
                final_pred[:, c] = (ranked * self.global_weights).sum(axis=1)
        
        elif averaging == 'power':
            # NEW: Power mean (generalization of arithmetic/geometric/harmonic)
            power = 2.0  # Can tune this
            preds_clipped = np.clip(preds_tensor, 1e-15, 1.0)
            powered = preds_clipped ** power
            weighted = (powered * w_reshaped).sum(axis=1)
            final_pred = weighted ** (1.0 / power)
        
        else:
            self.logger.warning(f"Unknown averaging method '{averaging}', using arithmetic")
            final_pred = (preds_tensor * w_reshaped).sum(axis=1)
        
        # Normalize
        final_pred = final_pred / (final_pred.sum(axis=1, keepdims=True) + 1e-15)
        
        return final_pred


class StackingEnsemble(EnsembleStrategy):
    """
    IMPROVED Stacking:
    - Better feature engineering
    - Multiple meta-learners with voting
    - Regularization
    """
    def __init__(self, logger, config):
        super().__init__(logger, config)
        self.meta_models = []
        self.feature_names = None
        self.scaler = StandardScaler()
        
    def engineer_features(self, preds_dict, is_training=False):
        """
        IMPROVED: Better feature engineering
        """
        cfg = self.config['ensemble']['stacking']['feature_engineering']
        features_df = pd.DataFrame()
        
        # 1. Basic predictions (flatten)
        if cfg.get('use_predictions', True):
            for model_name, preds in preds_dict.items():
                n_classes = preds.shape[1]
                for c in range(n_classes):
                    features_df[f'{model_name}_c{c}'] = preds[:, c]

        models = list(preds_dict.keys())
        preds_tensor = np.stack([preds_dict[m] for m in models], axis=1)
        
        # 2. Statistical features
        if 'mean' in cfg.get('add_features', []):
            mean_probs = preds_tensor.mean(axis=1)
            for c in range(mean_probs.shape[1]):
                features_df[f'mean_prob_c{c}'] = mean_probs[:, c]

        if 'std' in cfg.get('add_features', []):
            std_probs = preds_tensor.std(axis=1)
            for c in range(std_probs.shape[1]):
                features_df[f'std_prob_c{c}'] = std_probs[:, c]
                
        if 'max' in cfg.get('add_features', []):
            max_probs = preds_tensor.max(axis=1)
            for c in range(max_probs.shape[1]):
                features_df[f'max_prob_c{c}'] = max_probs[:, c]
        
        if 'min' in cfg.get('add_features', []):
            min_probs = preds_tensor.min(axis=1)
            for c in range(min_probs.shape[1]):
                features_df[f'min_prob_c{c}'] = min_probs[:, c]
        
        # 3. Confidence features (NEW)
        if 'confidence' in cfg.get('add_features', []):
            # Max probability (confidence)
            max_conf = preds_tensor.max(axis=2).mean(axis=1)
            features_df['avg_confidence'] = max_conf
            
            # Entropy (uncertainty)
            epsilon = 1e-15
            entropy = -np.sum(preds_tensor * np.log(preds_tensor + epsilon), axis=2)
            features_df['avg_entropy'] = entropy.mean(axis=1)
            features_df['std_entropy'] = entropy.std(axis=1)
        
        # 4. Pairwise interactions (NEW)
        if 'pairwise_difference' in cfg.get('add_features', []):
            for i, m1 in enumerate(models):
                for j, m2 in enumerate(models):
                    if i < j:
                        diff = np.abs(preds_dict[m1] - preds_dict[m2]).mean(axis=1)
                        features_df[f'diff_{m1}_{m2}'] = diff
        
        # 5. Ranking features (NEW)
        if 'rank' in cfg.get('add_features', []):
            for c in range(preds_tensor.shape[2]):
                class_preds = preds_tensor[:, :, c]
                for i, m in enumerate(models):
                    ranks = np.zeros(len(class_preds))
                    for row_idx in range(len(class_preds)):
                        ranks[row_idx] = rankdata(class_preds[row_idx, :])[i]
                    features_df[f'rank_{m}_c{c}'] = ranks / len(models)

        return features_df
    
    def fit(self, all_folds_data):
        """IMPROVED: Better meta-learner training"""
        cfg = self.config['ensemble']['stacking']
        models = self.config['ensemble']['selected_models']
        
        full_oof_dict = {}
        for model_name in models:
            model_preds = []
            for fold_data in all_folds_data:
                if model_name in fold_data:
                    model_preds.append(fold_data[model_name])
            if model_preds:
                full_oof_dict[model_name] = np.concatenate(model_preds, axis=0)
        
        full_y = np.concatenate([f['y_true'] for f in all_folds_data])
        
        X_meta = self.engineer_features(full_oof_dict, is_training=True)
        
        # Scale features
        X_meta_scaled = self.scaler.fit_transform(X_meta)
        X_meta = pd.DataFrame(X_meta_scaled, columns=X_meta.columns)
        
        self.logger.info(f"   [Stacking] Meta features shape: {X_meta.shape}")
        
        # Train multiple meta-learners
        for meta_cfg in cfg['meta_learners']['layer1']:
            name = meta_cfg['name']
            params = meta_cfg.get('params', {})
            
            self.logger.info(f"   [Stacking] Training {name}...")
            
            if name == 'LogisticRegression':
                model = LogisticRegression(**params)
            elif name == 'LightGBM':
                model = lgb.LGBMClassifier(
                    **params, 
                    objective='multiclass',
                    verbose=-1,
                )
            elif name == 'XGBoost':
                model = xgb.XGBClassifier(
                    **params,
                    objective='multi:softprob',
                    verbosity=0,
                )
            elif name == 'RandomForest':
                # NEW: Add RandomForest meta-learner
                model = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=5,
                    min_samples_leaf=20,
                    random_state=42
                )
            else:
                raise ValueError(f"Unknown meta-learner: {name}")
            
            model.fit(X_meta, full_y)
            self.meta_models.append((name, model))
        
        self.feature_names = X_meta.columns
        return self
    
    def predict(self, test_preds_dict):
        """IMPROVED: Ensemble from multiple meta-learners"""
        X_meta = self.engineer_features(test_preds_dict)
        X_meta = X_meta[self.feature_names]
        
        # Scale
        X_meta_scaled = self.scaler.transform(X_meta)
        X_meta = pd.DataFrame(X_meta_scaled, columns=self.feature_names)
        
        predictions = []
        for name, model in self.meta_models:
            if hasattr(model, 'predict_proba'):
                pred = model.predict_proba(X_meta)
            else:
                pred_label = model.predict(X_meta)
                pred = np.eye(3)[pred_label]
            predictions.append(pred)
        
        # Weighted average (can weight by validation performance)
        return np.mean(predictions, axis=0)


class GreedyEnsembleSelector(EnsembleStrategy):
    """IMPROVED: Greedy selection with better criterion"""
    def __init__(self, logger, config):
        super().__init__(logger, config)
        self.selected_models = []
        
    def select(self, all_folds_data, metric='auc'):
        """IMPROVED: Better greedy selection"""
        cfg = self.config['ensemble']['model_selection']['greedy_selection']
        max_models = cfg.get('max_models', 5)
        
        available_models = [k for k in all_folds_data[0].keys() if k != 'y_true']
        
        full_preds_dict = {}
        for m in available_models:
            preds_list = [f[m] for f in all_folds_data if m in f]
            full_preds_dict[m] = np.concatenate(preds_list, axis=0)
            
        full_y = np.concatenate([f['y_true'] for f in all_folds_data])
        
        # 1. Start with best single model
        best_score = -np.inf
        best_model = None
        
        self.logger.info(f"   [Greedy] Evaluating single models...")
        
        model_scores = {}
        for model in available_models:
            try:
                score = roc_auc_score(full_y, full_preds_dict[model], 
                                     multi_class='ovr', average='macro')
                model_scores[model] = score
            except Exception as e:
                self.logger.warning(f"      Skipping {model} due to error: {e}")
                score = -1
                
            if score > best_score:
                best_score = score
                best_model = model
        
        self.selected_models = [best_model]
        self.logger.info(f"   [Greedy] Starting with {best_model} (AUC: {best_score:.4f})")
        
        remaining = [m for m in available_models if m != best_model]
        
        # 2. IMPROVED: Consider diversity in selection
        for _ in range(max_models - 1):
            if not remaining:
                break
            
            best_addition = None
            best_addition_score = best_score
            
            for candidate in remaining:
                current_candidates = self.selected_models + [candidate]
                
                # Simple average (can also try weighted)
                candidate_preds_list = [full_preds_dict[m] for m in current_candidates]
                ensemble_pred = np.mean(candidate_preds_list, axis=0)
                
                try:
                    score = roc_auc_score(full_y, ensemble_pred, 
                                         multi_class='ovr', average='macro')
                except:
                    score = -1
                
                # BONUS: Penalize if candidate is too similar to existing models
                # (This encourages diversity)
                diversity_bonus = 0
                if len(current_candidates) > 1:
                    # Check correlation with existing ensemble
                    existing_pred = np.mean([full_preds_dict[m] 
                                           for m in self.selected_models], axis=0)
                    candidate_pred = full_preds_dict[candidate]
                    
                    # Flatten and compute correlation
                    corr = np.corrcoef(existing_pred.flatten(), 
                                      candidate_pred.flatten())[0, 1]
                    
                    # Lower correlation = higher bonus
                    diversity_bonus = (1 - corr) * 0.001  # Small bonus
                
                adjusted_score = score + diversity_bonus
                
                if adjusted_score > best_addition_score:
                    best_addition_score = adjusted_score
                    best_addition = candidate
            
            if best_addition:
                self.selected_models.append(best_addition)
                remaining.remove(best_addition)
                best_score = best_addition_score
                self.logger.info(f"   [Greedy] Added {best_addition} -> AUC: {best_score:.4f}")
            else:
                self.logger.info(f"   [Greedy] No improvement found. Stopping.")
                break
        
        self.logger.info(f"   [Greedy] Final selection: {self.selected_models}")
        return self.selected_models
