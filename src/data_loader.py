import pandas as pd
import numpy as np  # <--- Cần thêm thư viện này
from sklearn.model_selection import train_test_split

class DataLoader:
    def __init__(self, config):
        self.config = config
        self.target_col = config['data']['target_col']
    
    def load_data(self):
        print(f"   -> Loading data from {self.config['data']['path']}...")
        df = pd.read_csv(self.config['data']['path'])
        
        # --- BƯỚC FIX LỖI INF ---
        # Kiểm tra xem có bao nhiêu giá trị vô cực
        inf_count = np.isinf(df.select_dtypes(include=np.number)).sum().sum()
        if inf_count > 0:
            print(f"   ⚠️ WARNING: Found {inf_count} infinite values. Replacing with NaN...")
            # Thay thế inf và -inf bằng NaN
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
        # ------------------------

        # Tách Feature và Target
        # Lưu ý: Cần drop cả các cột không dùng train như 'detailed_label' nếu còn sót
        cols_to_drop = [self.target_col, 'subject_id', 'hadm_id']
        
        # Kiểm tra xem detailed_label có trong df không để drop (tránh lỗi key error)
        if 'detailed_label' in df.columns:
            cols_to_drop.append('detailed_label')

        X = df.drop(columns=cols_to_drop)
        y = df[self.target_col]
        
        # Stratified Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.config['data']['test_size'],
            random_state=self.config['data']['random_state'],
            stratify=y
        )
        
        return X_train, X_test, y_train, y_test