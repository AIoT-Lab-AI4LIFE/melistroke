import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedKFold
from src.text.preprocessor import TextPreprocessor

class FusionProbDataset(Dataset):
    """
    ✅ SỬA: Dataset cho MULTICLASS late fusion.
    """
    def __init__(self, df, tokenizer, max_length):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.texts = df['combined_text'].tolist()
        
        # ✅ SỬA: Load 3 cột xác suất
        self.tab_prob_0 = df['tab_prob_0'].values.astype(np.float32)
        self.tab_prob_1 = df['tab_prob_1'].values.astype(np.float32)
        self.tab_prob_2 = df['tab_prob_2'].values.astype(np.float32)
        
        # ✅ SỬA: Labels là integer (0, 1, 2)
        self.labels = df['stroke_label'].values.astype(np.int64)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'tab_prob_0': torch.tensor(self.tab_prob_0[idx], dtype=torch.float32),
            'tab_prob_1': torch.tensor(self.tab_prob_1[idx], dtype=torch.float32),
            'tab_prob_2': torch.tensor(self.tab_prob_2[idx], dtype=torch.float32),
            'text_input_ids': encoding['input_ids'].flatten(),
            'text_attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)  # ← int64 for CE loss
        }


class FusionLeafDataset(Dataset):
    """Dataset cho CatBoost Leaf Embedding + Text fusion."""
    def __init__(self, df, catboost_backbone, feature_cols, tokenizer, max_length):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Precompute leaf indices using pipeline's transform
        X_tab = df[feature_cols].copy()
        X_tab = X_tab.replace([np.inf, -np.inf], np.nan)
        self.leaf_indices = catboost_backbone.get_leaf_indices(X_tab)  # [N, n_trees]

        # Text
        self.texts = df['combined_text'].tolist()

        # Labels
        self.labels = df['stroke_label'].values.astype(np.int64)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'leaf_indices': torch.tensor(self.leaf_indices[idx], dtype=torch.long),
            'text_input_ids': encoding['input_ids'].flatten(),
            'text_attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }

class FusionDataset(Dataset):
    def __init__(self, df, tabular_preprocessor, fitted_pipeline, tokenizer, max_length):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 1. Prepare Tabular
        # Lấy danh sách cột feature
        cols_to_use = tabular_preprocessor.num_cols + tabular_preprocessor.cat_cols
        X_raw = df[cols_to_use]
        
        # Transform bằng pipeline đã fit
        self.X_processed = fitted_pipeline.transform(X_raw)
        
        self.num_cont = tabular_preprocessor.num_cont_features
        
        # Tách Num và Cat
        self.X_cont = self.X_processed[:, :self.num_cont].astype(np.float32)
        X_cat_raw = self.X_processed[:, self.num_cont:].astype(np.float32)
        
        self.X_cat = np.zeros_like(X_cat_raw, dtype=np.int64)
        for i in range(X_cat_raw.shape[1]):
             self.X_cat[:, i] = np.clip(X_cat_raw[:, i], 0, None).astype(np.int64)

        # 2. Prepare Text
        self.texts = df['combined_text'].tolist()
        
        # 3. Label
        self.labels = df['stroke_label'].values.astype(np.int64)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Tabular
        x_cont = torch.tensor(self.X_cont[idx], dtype=torch.float32)
        x_cat = torch.tensor(self.X_cat[idx], dtype=torch.long)
        
        # Text
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'tab_cont': x_cont,
            'tab_cat': x_cat,
            'text_input_ids': encoding['input_ids'].flatten(),
            'text_attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }

def load_and_merge_data(config):
    """
    Load data từ file gộp duy nhất và tạo fold mới bằng StratifiedKFold.
    """
    # ✅ SỬA: Load file gộp
    data_path = config['paths']['data_path']
    df = pd.read_csv(data_path)
    
    # ✅ SỬA: Xử lý NaN/Inf
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    # ✅ SỬA: Tạo fold mới theo StratifiedKFold (MULTICLASS)
    target_col = config['paths']['target_col']
    n_folds = config['cv']['n_folds']
    random_state = config['cv']['random_state']
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    df['fold_id'] = -1
    
    for fold, (_, val_idx) in enumerate(skf.split(df, df[target_col])):
        df.loc[df.index[val_idx], 'fold_id'] = fold + 1
    
    # ✅ GIỮ NGUYÊN: Text Processing
    cli_col = config['paths']['text_col_clinical']
    rad_col = config['paths']['text_col_radiology']
    df[cli_col] = df[cli_col].fillna("no clinical history")
    df[rad_col] = df[rad_col].fillna("no radiology report")
    
    prep = TextPreprocessor()
    df['combined_text'] = df.apply(
        lambda x: prep.combine_notes(x[cli_col], x[rad_col]), axis=1
    )
    
    print(f"   📊 Final Dataset Size: {len(df)} | Classes: {df[target_col].value_counts().to_dict()}")
    return df
