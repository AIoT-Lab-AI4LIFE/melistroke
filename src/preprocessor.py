from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
import pandas as pd
import numpy as np

class DataPreprocessor:
    def __init__(self, X_train, explicit_cat_cols=None):
        """
        X_train: Dữ liệu dùng để fit
        explicit_cat_cols: List tên cột category (lấy từ config)
        """
        all_cols = X_train.columns.tolist()

        # 1. Xác định Cat Cols
        if explicit_cat_cols:
            # Lấy giao của config và cột thực tế có trong data
            self.cat_cols = [c for c in explicit_cat_cols if c in all_cols]
        else:
            # Fallback: Tự động nhận diện
            self.cat_cols = X_train.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()

        # 2. Xác định Num Cols
        self.num_cols = [c for c in all_cols if c not in self.cat_cols]
        
        # Metadata cho DL Wrapper
        self.num_cont_features = len(self.num_cols)

    def get_pipeline(self, model_type="tree"):
        # 1. Pipeline cho Số
        num_steps = [('imputer', SimpleImputer(strategy='median'))]
        if model_type in ["linear", "dl"]:
            num_steps.append(('scaler', StandardScaler()))
        num_pipe = Pipeline(num_steps)

        # 2. Pipeline cho Category
        if model_type == "dl":
            cat_pipe = Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
            ])
        else:
            cat_pipe = Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ])

        return ColumnTransformer([
            ('num', num_pipe, self.num_cols),
            ('cat', cat_pipe, self.cat_cols)
        ])