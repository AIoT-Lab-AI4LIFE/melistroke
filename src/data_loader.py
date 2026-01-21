import pandas as pd
import numpy as np

class DataLoader:
    def __init__(self, config):
        self.config = config
        
        # Lấy config của dataset hiện tại
        dataset_name = config.get('current_dataset')
        if not dataset_name or dataset_name not in config['datasets']:
            raise ValueError(f"Dataset '{dataset_name}' not found in config['datasets']")
            
        self.ds_config = config['datasets'][dataset_name]
        self.data_path = self.ds_config['path']
        self.target_col = self.ds_config['target_col']
        self.drop_cols = self.ds_config.get('drop_cols', [])

    def load_data(self):
        print(f"   -> Loading data from: {self.data_path}")
        df = pd.read_csv(self.data_path)
        
        # Fix Inf
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        
        # Drop columns
        cols_to_exclude = [self.target_col] + self.drop_cols
        existing_cols = [c for c in cols_to_exclude if c in df.columns]
        
        X = df.drop(columns=existing_cols)
        y = df[self.target_col]
        
        return X, y