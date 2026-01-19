from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
import pandas as pd

class DataPreprocessor:
    def __init__(self, X_train):
        # Tự động nhận diện cột
        self.cat_cols = [c for c in X_train.columns if X_train[c].dtype == "object" or c == 'race']
        self.num_cols = [c for c in X_train.columns if c not in self.cat_cols]
        
        # Lưu lại số lượng cột để Wrapper biết cách cắt dữ liệu
        self.num_cont_features = len(self.num_cols)

    def get_pipeline(self, model_type="tree"):
        """
        model_type: 'linear', 'tree', hoặc 'dl' (deep learning)
        """
        # 1. Xử lý số: Luôn Scale cho DL
        num_steps = [('imputer', SimpleImputer(strategy='median'))]
        if model_type in ["linear", "dl"]:
            num_steps.append(('scaler', StandardScaler()))
        
        num_pipeline = Pipeline(num_steps)

        # 2. Xử lý Category
        if model_type == "dl":
            # Transformer cần Ordinal Encoding (0, 1, 2...)
            # handle_unknown='use_encoded_value' để tránh lỗi khi gặp category lạ
            cat_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
            ])
        else:
            # Tree/Linear dùng OneHot
            cat_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ])

        # 3. Kết hợp
        # QUAN TRỌNG: Với DL, ta buộc thứ tự Numerical trước, Categorical sau để dễ slicing trong Wrapper
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', num_pipeline, self.num_cols),
                ('cat', cat_pipeline, self.cat_cols)
            ]
        )
        return preprocessor