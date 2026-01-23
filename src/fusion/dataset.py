import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from src.text.preprocessor import TextPreprocessor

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
    """Load 2 CSV, Merge Left Join vào Tabular, điền text rỗng"""
    # Load Tabular
    df_tab = pd.read_csv(config['paths']['tabular_path'])
    
    # === FIX LỖI INF TẠI ĐÂY ===
    # Thay thế vô cực bằng NaN để SimpleImputer xử lý được
    df_tab.replace([np.inf, -np.inf], np.nan, inplace=True)
    # ===========================

    # Load Text
    df_note = pd.read_csv(config['paths']['note_path'])
    
    # Merge
    df_merged = df_tab.merge(df_note, on=config['paths']['id_col'], how='left')
    
    # Fill Missing Text
    cli_col = config['paths']['text_col_clinical']
    rad_col = config['paths']['text_col_radiology']
    df_merged[cli_col] = df_merged[cli_col].fillna("no clinical history")
    df_merged[rad_col] = df_merged[rad_col].fillna("no radiology report")
    
    # Combine
    prep = TextPreprocessor()
    df_merged['combined_text'] = df_merged.apply(
        lambda x: prep.combine_notes(x[cli_col], x[rad_col]), axis=1
    )
    
    return df_merged