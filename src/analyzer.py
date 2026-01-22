import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import shap
import os
import torch
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

class ModelAnalyzer:
    def __init__(self, config, model_name, output_dir="./analysis_results"):
        self.config = config
        self.model_name = model_name
        self.output_dir = os.path.join(output_dir, model_name)
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Load Model
        model_path = os.path.join(config['output']['result_dir'], 'models', f"{model_name}.joblib")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        print(f"Loading model: {model_name}...")
        self.pipeline = joblib.load(model_path)
        self.model = self.pipeline.named_steps['clf']
        self.preprocessor = self.pipeline.named_steps['prep']

    def _prepare_data(self, X, y):
        """Transform data qua Preprocessor để model hiểu"""
        # Transform X (như lúc train)
        X_trans = self.preprocessor.transform(X)
        
        # Lấy tên cột sau khi biến đổi (quan trọng để vẽ biểu đồ)
        try:
            # Nếu dùng ColumnTransformer
            feature_names = []
            # Num cols
            feature_names.extend(self.preprocessor.transformers_[0][2])
            # Cat cols (sau khi OneHot hoặc Ordinal)
            cat_transformer = self.preprocessor.transformers_[1][1]
            cat_cols = self.preprocessor.transformers_[1][2]
            
            if hasattr(cat_transformer, 'get_feature_names_out'):
                # OneHot (ML)
                feature_names.extend(cat_transformer.get_feature_names_out(cat_cols))
            else:
                # Ordinal (DL) - giữ nguyên tên cột
                feature_names.extend(cat_cols)
        except:
            # Fallback nếu không lấy được tên
            feature_names = [f"Feature_{i}" for i in range(X_trans.shape[1])]
            
        return X_trans, y, feature_names

    def plot_confusion_matrix(self, X_test, y_test):
        print("   -> Generating Confusion Matrix...")
        y_pred = self.pipeline.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        # Vẽ 2 biểu đồ: Số lượng và Phần trăm
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 1. Raw Counts
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0], cbar=False)
        axes[0].set_title(f'{self.model_name} - Confusion Matrix (Count)')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        axes[0].set_xticklabels(['Non-Stroke', 'Stroke'])
        axes[0].set_yticklabels(['Non-Stroke', 'Stroke'])

        # 2. Normalized
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Greens', ax=axes[1], cbar=False)
        axes[1].set_title(f'{self.model_name} - Confusion Matrix (Normalized)')
        axes[1].set_xlabel('Predicted')
        axes[1].set_yticklabels([]) # Hide y labels for second plot

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "confusion_matrix.png"))
        plt.close()

    def explain_features_shap(self, X_test, sample_size=50): # Giảm sample xuống 50 vì Kernel chạy chậm hơn
        """
        Dùng SHAP KernelExplainer (Black-box) để đảm bảo chạy được 100%
        bất kể model bên trong có cấu trúc dị như thế nào.
        """
        print(f"   -> Calculating SHAP values using KernelExplainer (samples={sample_size})...")
        
        # 1. Chuẩn bị dữ liệu sạch
        X_trans, _, feature_names = self._prepare_data(X_test, None)
        
        # 2. Lấy mẫu background (Kích thước nhỏ để chạy cho nhanh)
        # KernelExplainer cần so sánh với một mẫu nền (background)
        if X_trans.shape[0] > sample_size:
            # Lấy ngẫu nhiên
            indices = np.random.choice(X_trans.shape[0], sample_size, replace=False)
            X_sample = X_trans[indices]
        else:
            X_sample = X_trans

        # 3. Định nghĩa hàm dự đoán (Wrapper function)
        # Hàm này nhận vào numpy array và trả về xác suất lớp Stroke (1)
        def predict_fn(data):
            # data là numpy array float32
            # Model XGBoost/Sklearn nhận input này bình thường
            return self.model.predict_proba(data)[:, 1]

        # 4. Chạy SHAP (Bọc trong try-except để bắt mọi lỗi)
        try:
            # Dùng KernelExplainer: Chậm hơn nhưng an toàn tuyệt đối
            # Nó coi model là hộp đen, chỉ cần predict chạy được là nó chạy được
            explainer = shap.KernelExplainer(predict_fn, X_sample)
            
            # Tính SHAP values cho chính tập mẫu đó (để vẽ hình)
            shap_values = explainer.shap_values(X_sample, nsamples=100, silent=True)
            
            # KernelExplainer trả về list [shap_values_class_0, shap_values_class_1] hoặc array
            if isinstance(shap_values, list):
                shap_values_target = shap_values[1] # Lấy lớp 1 (Stroke)
            elif len(shap_values.shape) == 3:
                shap_values_target = shap_values[:, :, 1]
            else:
                shap_values_target = shap_values

            # 5. Vẽ hình
            print("      Drawing SHAP plots...")
            # Summary Plot
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values_target, X_sample, feature_names=feature_names, show=False)
            plt.title(f"SHAP Feature Importance - {self.model_name}")
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, "shap_summary.png"))
            plt.close()
            
            # Bar Plot
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values_target, X_sample, feature_names=feature_names, plot_type="bar", show=False)
            plt.title(f"Mean |SHAP| - {self.model_name}")
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, "shap_bar.png"))
            plt.close()
            
            print("      ✅ SHAP plots saved.")

        except Exception as e:
            print(f"      ⚠️ SHAP still failed: {e}")
            import traceback
            traceback.print_exc()

    def analyze_errors(self, X_test, y_test, original_df_test):
        """
        Xuất ra file CSV chứa các ca dự đoán sai để bác sĩ phân tích
        original_df_test: DataFrame chứa subject_id để truy vết
        """
        print("   -> Exporting Error Analysis...")
        y_pred = self.pipeline.predict(X_test)
        y_prob = self.pipeline.predict_proba(X_test)[:, 1]
        
        # Tạo DataFrame kết quả
        res_df = original_df_test.copy()
        res_df['True_Label'] = y_test.values
        res_df['Pred_Label'] = y_pred
        res_df['Prob_Stroke'] = y_prob
        
        # Lọc các ca sai
        # False Positive: Đoán Stroke (1) nhưng thật là Non-Stroke (0)
        fp_df = res_df[(res_df['True_Label'] == 0) & (res_df['Pred_Label'] == 1)]
        
        # False Negative: Đoán Non-Stroke (0) nhưng thật là Stroke (1) -> NGUY HIỂM
        fn_df = res_df[(res_df['True_Label'] == 1) & (res_df['Pred_Label'] == 0)]
        
        # Lưu file
        fp_df.to_csv(os.path.join(self.output_dir, "error_FalsePositives.csv"), index=False)
        fn_df.to_csv(os.path.join(self.output_dir, "error_FalseNegatives_DANGEROUS.csv"), index=False)
        
        print(f"      Saved {len(fp_df)} False Positives.")
        print(f"      Saved {len(fn_df)} False Negatives (Critical Misses).")