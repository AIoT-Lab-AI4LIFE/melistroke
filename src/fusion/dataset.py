import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedKFold
from src.text.preprocessor import TextPreprocessor

class FusionProbDataset(Dataset):
    """Dataset cho late fusion: tabular prob (scalar) + text inputs."""
    def __init__(self, df, tokenizer, max_length):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.texts = df['combined_text'].tolist()
        self.tab_prob = df['tab_prob'].values.astype(np.float32)
        self.labels = df['stroke_label'].values.astype(np.float32)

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
            'tab_prob': torch.tensor(self.tab_prob[idx], dtype=torch.float32),
            'text_input_ids': encoding['input_ids'].flatten(),
            'text_attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(self.labels[idx], dtype=torch.float32)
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
        self.labels = df['stroke_label'].values.astype(np.float32)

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
            'label': torch.tensor(self.labels[idx], dtype=torch.float32)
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
        self.labels = df['stroke_label'].values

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
            'label': torch.tensor(self.labels[idx], dtype=torch.float32)
        }

def load_and_merge_data(config):
    """
    Load data aligned with Snapshot logic.
    """
    # 1. Load Tabular & Text
    df_tab = pd.read_csv(config['paths']['tabular_path'])
    df_tab.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_note = pd.read_csv(config['paths']['note_path'])
    
    # 2. MERGE LOGIC: ưu tiên snapshot nếu có
    snapshot_path = "configs/text_folds_snapshot.csv"
    if os.path.exists(snapshot_path):
        print(f"   📖 Loading Snapshot: {snapshot_path}")
        df_snapshot = pd.read_csv(snapshot_path)
        df_main = df_tab.merge(df_snapshot[['hadm_id', 'fold_id']], on='hadm_id', how='inner')
        df_merged = df_main.merge(df_note, on=config['paths']['id_col'], how='inner')
    else:
        print(f"   ⚠️ Snapshot not found at {snapshot_path}; falling back to fresh StratifiedKFold.")
        df_merged = df_tab.merge(df_note, on=config['paths']['id_col'], how='inner')
        # Tạo fold_id mới theo label
        target_col = config['paths']['target_col']
        skf = StratifiedKFold(n_splits=config['cv']['n_folds'], shuffle=True, random_state=config['cv']['random_state'])
        df_merged['fold_id'] = -1
        for fold, (_, val_idx) in enumerate(skf.split(df_merged, df_merged[target_col])):
            df_merged.loc[df_merged.index[val_idx], 'fold_id'] = fold + 1
    
    # 3. Text Processing
    cli_col = config['paths']['text_col_clinical']
    rad_col = config['paths']['text_col_radiology']
    df_merged[cli_col] = df_merged[cli_col].fillna("no clinical history")
    df_merged[rad_col] = df_merged[rad_col].fillna("no radiology report")
    
    prep = TextPreprocessor()
    df_merged['combined_text'] = df_merged.apply(
        lambda x: prep.combine_notes(x[cli_col], x[rad_col]), axis=1
    )
    
    print(f"   📊 Final Aligned Dataset Size: {len(df_merged)} (Should be 18172 if using snapshot)")
    return df_merged
