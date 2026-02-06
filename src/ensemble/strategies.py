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
                n11 = ((pred1 == 1) & (pred2 == 1) & (y_true == 1)).sum() # Cùng đúng (Positive) - Simplified
                # (Lưu ý: Q-stat binary truyền thống tính dựa trên output labels, không hẳn là error vector như multiclass, 
                # nhưng ở đây giữ logic cũ cho tương thích ngược nếu cần)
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
    """Wrapper để calibrate predictions"""
    def __init__(self, logger, method='isotonic'):
        self.logger = logger
        self.method = method
        self.calibrators = {}
        
    def fit(self, fold_data_dict, y_true):
        # fold_data_dict: Dict[model_name] -> (N, 3)
        self.logger.info(f"   [Calibration] Using {self.method} calibration (One-vs-Rest)...")
        
        for model_name, preds in fold_data_dict.items():
            n_classes = preds.shape[1]
            self.calibrators[model_name] = []
            
            for c in range(n_classes):
                # Target binary cho class c
                y_true_binary = (y_true == c).astype(int)
                prob_c = preds[:, c]
                
                if self.method == 'isotonic':
                    calibrator = IsotonicRegression(out_of_bounds='clip')
                elif self.method == 'platt':
                    calibrator = LogisticRegression()
                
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
                    calib_preds[:, c] = self.calibrators[model_name][c].predict(prob_c)
                
                # Normalize lại để tổng = 1 (quan trọng cho multiclass)
                row_sums = calib_preds.sum(axis=1, keepdims=True)
                calibrated_dict[model_name] = calib_preds / (row_sums + 1e-15)
            else:
                calibrated_dict[model_name] = preds
                
        return calibrated_dict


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
        
    def fit_fold(self, oof_dict, y_true, fold_id):
        """
        Fit weights cho 1 fold (Hỗ trợ Multiclass 3D Tensor)
        
        Args:
            oof_dict: Dictionary {model_name: np.ndarray (N_samples, N_classes)}
            y_true: np.ndarray (N_samples,)
            fold_id: int
            
        Returns:
            weights: np.ndarray (n_models,)
            threshold: None (Không dùng threshold cho Multiclass, dùng argmax)
        """
        # 1. Chuyển Dict thành 3D Tensor: (N_samples, N_models, N_classes)
        models = list(oof_dict.keys())
        # List các ma trận (N, C) -> Stack lại theo axis 1
        preds_tensor = np.stack([oof_dict[m] for m in models], axis=1) 
        n_models = len(models)
        
        cfg = self.config['ensemble']['weighted']
        objective = cfg.get('objective', 'neg_log_loss')
        method = cfg.get('method', 'SLSQP')
        
        # 2. Định nghĩa hàm Loss để tối ưu
        def loss_func(weights):
            # weights shape: (n_models,)
            # Reshape để broadcast: (1, n_models, 1) * (N_samples, n_models, n_classes)
            w_reshaped = weights.reshape(1, -1, 1)
            
            # Tính tổng có trọng số theo trục models (axis 1)
            # Kết quả: (N_samples, n_classes)
            final_pred = (preds_tensor * w_reshaped).sum(axis=1)
            
            # Đảm bảo tổng xác suất = 1 và tránh log(0)
            # (Thực tế nếu sum(weights)=1 thì final_pred cũng tự sum=1, nhưng clip cho an toàn số học)
            final_pred = np.clip(final_pred, 1e-15, 1 - 1e-15)
            # Normalize lại lần nữa cho chắc chắn
            final_pred = final_pred / final_pred.sum(axis=1, keepdims=True)
            
            if objective == 'neg_log_loss':
                return log_loss(y_true, final_pred)
            
            elif objective == 'auc':
                # Multiclass AUC (Macro OVR) - Dấu âm để minimize
                try:
                    score = roc_auc_score(y_true, final_pred, multi_class='ovr', average='macro')
                except ValueError:
                    score = 0.5
                return -score
                
            elif objective == 'f1':
                # F1 Macro (Dùng argmax để lấy nhãn)
                # Lưu ý: Hàm này rời rạc, khó tối ưu bằng SLSQP (đạo hàm), nên dùng Differential Evolution
                y_pred_label = np.argmax(final_pred, axis=1)
                score = f1_score(y_true, y_pred_label, average='macro')
                return -score
            
            else:
                return log_loss(y_true, final_pred)
        
        # 3. Cấu hình bài toán tối ưu
        # Ràng buộc: Tổng trọng số = 1
        constraints = ({'type': 'eq', 'fun': lambda w: 1 - np.sum(w)})
        # Giới hạn: Trọng số từ 0 đến 1
        bounds = [(0.0, 1.0)] * n_models
        # Khởi tạo: Trọng số đều nhau
        initial_weights = np.array([1.0 / n_models] * n_models)
        
        # 4. Chạy tối ưu
        if method == 'SLSQP':
            result = minimize(
                loss_func, initial_weights, 
                method='SLSQP', 
                bounds=bounds, 
                constraints=constraints,
                options={'maxiter': 300, 'ftol': 1e-6}
            )
            weights = result.x
            
        elif method == 'differential_evolution':
            # DE tốt hơn cho hàm rời rạc (như F1) hoặc hàm loss phức tạp
            result = differential_evolution(
                loss_func,
                bounds=bounds,
                seed=42,
                maxiter=100,
                polish=True # Refine lại bằng local optimizer sau khi tìm global
            )
            weights = result.x
            # DE không hỗ trợ constraints sum=1 trực tiếp, nên cần normalize thủ công
            weights = weights / np.sum(weights)
            
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Clip weights để loại bỏ số âm cực nhỏ do sai số máy tính (vd: -1e-18)
        weights = np.clip(weights, 0, 1)
        weights = weights / np.sum(weights) # Normalize lần cuối
        
        return weights, None # Multiclass không trả về threshold
    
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
                
                # SỬA: Tạo Dictionary thay vì DataFrame
                oof_dict = {m: fold_data[m] for m in models if m in fold_data}
                
                # Truyền Dictionary vào fit_fold
                weights, threshold = self.fit_fold(oof_dict, y_true, fold_id)
                self.fold_weights.append(weights)
                self.fold_thresholds.append(threshold)
                
                weight_dict = dict(zip(models, np.round(weights, 4)))
                self.logger.info(f"      Fold {fold_id+1} Weights: {weight_dict}")
            
            self.models = models
            self.global_weights = np.mean(self.fold_weights, axis=0)
            
            # SỬA: Kiểm tra nếu threshold là None (trường hợp Multiclass) thì bỏ qua
            if any(t is None for t in self.fold_thresholds):
                self.optimal_threshold = None
            else:
                self.optimal_threshold = np.mean(self.fold_thresholds)
            
            self.logger.info(f"\n   Global Weights: {dict(zip(models, np.round(self.global_weights, 4)))}")
            
            # Chỉ log threshold nếu nó tồn tại (bài toán Binary F1)
            if objective == 'f1' and self.optimal_threshold is not None:
                self.logger.info(f"   Global Threshold: {self.optimal_threshold:.3f}")
            
        elif mode == 'global':
            self.logger.warning("   [Weighted] Global optimization (potential leakage!)")
            models = self.config['ensemble']['selected_models']
            
            # SỬA: Gộp toàn bộ thành Dict lớn
            full_oof_dict = {}
            for m in models:
                # Chỉ lấy model có trong data
                model_preds = [f[m] for f in all_folds_data if m in f]
                if model_preds:
                    full_oof_dict[m] = np.concatenate(model_preds, axis=0)
                    
            full_y = np.concatenate([f['y_true'] for f in all_folds_data])
            
            weights, threshold = self.fit_fold(full_oof_dict, full_y, -1)
            self.global_weights = weights
            self.optimal_threshold = threshold # threshold có thể là None, không sao
            self.models = models
            
            weight_dict = dict(zip(models, np.round(self.global_weights, 4)))
            self.logger.info(f"      Global Weights: {weight_dict}")
        
        return self
    
    def predict(self, test_preds_dict, averaging='arithmetic'):
        """
        Ensemble predictions với nhiều phương pháp averaging
        
        Args:
            test_preds_dict: Dict[model -> (N, C)]
            averaging: str - Phương pháp averaging
                - 'arithmetic': Weighted average
                - 'geometric': Geometric mean
                - 'harmonic': Harmonic mean
                - 'rank': Rank averaging
        
        Returns:
            final_pred: np.ndarray (N, C) - Normalized probabilities
        """
        # Stack thành (N, M, C)
        preds_tensor = np.stack([test_preds_dict[m] for m in self.models], axis=1)
        w_reshaped = self.global_weights.reshape(1, -1, 1)
        
        if averaging == 'arithmetic':
            # Weighted arithmetic mean
            final_pred = (preds_tensor * w_reshaped).sum(axis=1)
        
        elif averaging == 'geometric':
            # Weighted geometric mean: exp(sum(w * log(p)))
            # Clip để tránh log(0)
            preds_clipped = np.clip(preds_tensor, 1e-15, 1.0)
            log_preds = np.log(preds_clipped)
            final_pred = np.exp((log_preds * w_reshaped).sum(axis=1))
        
        elif averaging == 'harmonic':
            # Weighted harmonic mean: 1 / sum(w / p)
            # Clip để tránh chia cho 0
            preds_clipped = np.clip(preds_tensor, 1e-15, 1.0)
            inv_preds = 1.0 / preds_clipped
            final_pred = 1.0 / ((inv_preds * w_reshaped).sum(axis=1) + 1e-15)
        
        elif averaging == 'rank':
            # Rank averaging: Convert probabilities to ranks, then average
            n_samples, n_models, n_classes = preds_tensor.shape
            ranked_preds = np.zeros_like(preds_tensor)
            
            # Rank predictions for each sample and class
            for i in range(n_samples):
                for c in range(n_classes):
                    # Get predictions for this class across all models
                    class_preds = preds_tensor[i, :, c]
                    # Convert to ranks (higher prob = higher rank)
                    ranks = rankdata(class_preds, method='average')
                    # Normalize ranks to [0, 1]
                    ranked_preds[i, :, c] = ranks / n_models
            
            # Weighted average of ranks
            final_pred = (ranked_preds * w_reshaped).sum(axis=1)
        
        else:
            # Default to arithmetic if method not recognized
            self.logger.warning(f"Unknown averaging method '{averaging}', using arithmetic")
            final_pred = (preds_tensor * w_reshaped).sum(axis=1)
        
        # Normalize để tổng xác suất = 1
        final_pred = final_pred / (final_pred.sum(axis=1, keepdims=True) + 1e-15)
        
        return final_pred


class StackingEnsemble(EnsembleStrategy):
    """
    Stacking với feature engineering (Hỗ trợ Multiclass)
    """
    def __init__(self, logger, config):
        super().__init__(logger, config)
        self.meta_models = []
        self.feature_names = None
        
    def engineer_features(self, preds_dict):
        """
        Tạo features từ dictionary các predictions.
        Input: preds_dict = { 'XGBoost': array(N, 3), 'LightGBM': array(N, 3), ... }
        Output: DataFrame (N, features) với các cột đã được làm phẳng.
        """
        cfg = self.config['ensemble']['stacking']['feature_engineering']
        features_df = pd.DataFrame()
        
        # 1. Basic Features: Flatten các xác suất (ModelA_c0, ModelA_c1, ModelA_c2)
        if not cfg.get('use_predictions', True):
            # Nếu config tắt use_predictions thì thôi, nhưng thường là True
            pass
        else:
            for model_name, preds in preds_dict.items():
                n_classes = preds.shape[1]
                for c in range(n_classes):
                    # Tạo cột: XGBoost_c0, XGBoost_c1, XGBoost_c2
                    features_df[f'{model_name}_c{c}'] = preds[:, c]

        # 2. Advanced Features (Optional)
        # Tính toán thống kê trên hàng ngang (row-wise)
        # Gom tất cả preds lại thành tensor (N, Models, Classes) để tính toán
        models = list(preds_dict.keys())
        preds_tensor = np.stack([preds_dict[m] for m in models], axis=1) # (N, M, C)
        
        if 'mean' in cfg.get('add_features', []):
            # Trung bình xác suất của các model cho từng class
            mean_probs = preds_tensor.mean(axis=1) # (N, C)
            for c in range(mean_probs.shape[1]):
                features_df[f'mean_prob_c{c}'] = mean_probs[:, c]

        if 'std' in cfg.get('add_features', []):
            # Độ lệch chuẩn giữa các model (đo sự bất đồng quan điểm)
            std_probs = preds_tensor.std(axis=1)
            for c in range(std_probs.shape[1]):
                features_df[f'std_prob_c{c}'] = std_probs[:, c]
                
        if 'max' in cfg.get('add_features', []):
            max_probs = preds_tensor.max(axis=1)
            for c in range(max_probs.shape[1]):
                features_df[f'max_prob_c{c}'] = max_probs[:, c]

        return features_df
    
    def fit(self, all_folds_data):
        """Fit meta-learners using OOF predictions"""
        cfg = self.config['ensemble']['stacking']
        models = self.config['ensemble']['selected_models']
        
        # --- SỬA ĐỔI CHÍNH Ở ĐÂY ---
        # Thay vì tạo DataFrame, ta tạo Dictionary gom dữ liệu từ các folds
        full_oof_dict = {}
        
        # 1. Gộp predictions từ 5 folds lại cho từng model
        for model_name in models:
            model_preds = []
            for fold_data in all_folds_data:
                if model_name in fold_data:
                    # fold_data[model_name] đang là ma trận (N_fold, 3)
                    model_preds.append(fold_data[model_name])
            
            if model_preds:
                # Nối dọc lại -> (N_total, 3)
                full_oof_dict[model_name] = np.concatenate(model_preds, axis=0)
        
        # 2. Gộp nhãn y_true
        full_y = np.concatenate([f['y_true'] for f in all_folds_data])
        
        # 3. Feature engineering (Truyền Dict vào, nhận lại DataFrame phẳng)
        X_meta = self.engineer_features(full_oof_dict)
        
        self.logger.info(f"   [Stacking] Meta features shape: {X_meta.shape}")
        
        # 4. Train các meta-learners
        for meta_cfg in cfg['meta_learners']['layer1']:
            name = meta_cfg['name']
            params = meta_cfg.get('params', {})
            
            self.logger.info(f"   [Stacking] Training {name}...")
            
            # Khởi tạo model (Sklearn tự handle Multiclass nếu full_y có 3 lớp)
            if name == 'LogisticRegression':
                # multi_class='multinomial' được kích hoạt tự động
                model = LogisticRegression(**params)
            elif name == 'LightGBM':
                # Cần thêm objective multiclass
                model = lgb.LGBMClassifier(**params, objective='multiclass', verbose=-1)
            elif name == 'XGBoost':
                # Cần thêm objective multiclass
                model = xgb.XGBClassifier(**params, objective='multi:softprob', verbosity=0)
            else:
                raise ValueError(f"Unknown meta-learner: {name}")
            
            model.fit(X_meta, full_y)
            self.meta_models.append((name, model))
        
        self.feature_names = X_meta.columns
        return self
    
    def predict(self, test_preds_dict):
        """
        Ensemble predictions từ nhiều meta-learners
        Input: test_preds_dict (Dictionary chứa predictions trên tập Test của các base models)
        """
        # 1. Tạo features từ test predictions (giống hệt lúc train)
        X_meta = self.engineer_features(test_preds_dict)
        
        # Đảm bảo thứ tự cột khớp với lúc train
        X_meta = X_meta[self.feature_names]
        
        predictions = []
        for name, model in self.meta_models:
            if hasattr(model, 'predict_proba'):
                # Predict proba trả về (N, 3)
                pred = model.predict_proba(X_meta)
            else:
                # Nếu model không có proba, fallback one-hot (ít khi xảy ra với stacking)
                pred_label = model.predict(X_meta)
                pred = np.eye(3)[pred_label]
                
            predictions.append(pred)
        
        # Trung bình cộng xác suất của các Meta-learners (nếu dùng nhiều meta)
        # Kết quả trả về: (N, 3)
        return np.mean(predictions, axis=0)


class GreedyEnsembleSelector(EnsembleStrategy):
    """Greedy forward selection (Fixed for Multiclass)"""
    def __init__(self, logger, config):
        super().__init__(logger, config)
        self.selected_models = []
        
    def select(self, all_folds_data, metric='auc'):
        """Greedy selection dựa trên metric"""
        cfg = self.config['ensemble']['model_selection']['greedy_selection']
        max_models = cfg.get('max_models', 5)
        
        available_models = [k for k in all_folds_data[0].keys() if k != 'y_true']
        
        # SỬA: Dùng Dictionary thay vì DataFrame vì mỗi model là ma trận (N, 3)
        full_preds_dict = {}
        for m in available_models:
            # Gộp các fold lại
            preds_list = [f[m] for f in all_folds_data if m in f]
            full_preds_dict[m] = np.concatenate(preds_list, axis=0) # (N, 3)
            
        full_y = np.concatenate([f['y_true'] for f in all_folds_data])
        
        # 1. Start with best single model
        best_score = -np.inf
        best_model = None
        
        self.logger.info(f"   [Greedy] Evaluating single models...")
        
        for model in available_models:
            # Tính AUC Multiclass cho từng model
            try:
                score = roc_auc_score(full_y, full_preds_dict[model], multi_class='ovr', average='macro')
            except Exception as e:
                self.logger.warning(f"      Skipping {model} due to error: {e}")
                score = -1
                
            if score > best_score:
                best_score = score
                best_model = model
        
        self.selected_models = [best_model]
        self.logger.info(f"   [Greedy] Starting with {best_model} (AUC: {best_score:.4f})")
        
        remaining = [m for m in available_models if m != best_model]
        
        # 2. Add models greedily
        for _ in range(max_models - 1):
            if not remaining:
                break
            
            best_addition = None
            best_addition_score = best_score
            
            for candidate in remaining:
                current_candidates = self.selected_models + [candidate]
                
                # Tính trung bình cộng predictions của các model hiện tại
                # List comprehension -> Stack -> Mean axis 0
                candidate_preds_list = [full_preds_dict[m] for m in current_candidates]
                ensemble_pred = np.mean(candidate_preds_list, axis=0)
                
                try:
                    score = roc_auc_score(full_y, ensemble_pred, multi_class='ovr', average='macro')
                except:
                    score = -1
                
                if score > best_addition_score:
                    best_addition_score = score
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