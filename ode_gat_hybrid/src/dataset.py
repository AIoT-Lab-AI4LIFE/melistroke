import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np

class StrokeDataset(Dataset):
    def __init__(self, df: pd.DataFrame, config: dict, stats: dict | None = None):
        self.id_col = config['data']['id_col']
        self.time_col = config['data']['time_col']
        self.label_col = config['data']['label_col']
        self.feature_cols = config['data']['feature_cols']
        self.time_scale_days = float(config['data'].get('time_scale_days', 365.0))
        
        self.df = df.sort_values(by=[self.id_col, self.time_col]).copy()
        self.df[self.time_col] = pd.to_datetime(self.df[self.time_col])
        
        self.df[self.feature_cols] = self.df.groupby(self.id_col)[self.feature_cols].transform(lambda x: x.ffill().bfill())
        
        if stats is None:
            mean = self.df[self.feature_cols].mean()
            std = self.df[self.feature_cols].std() + 1e-8
        else:
            mean = stats['mean']
            std = stats['std']
        
        self.df[self.feature_cols] = self.df[self.feature_cols].fillna(mean)
        self.df[self.feature_cols] = (self.df[self.feature_cols] - mean) / std
        
        self.mean = mean
        self.std = std
        self.stats = {'mean': self.mean, 'std': self.std}
        
        self.patient_ids = self.df[self.id_col].unique()

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        pid = self.patient_ids[idx]
        p_df = self.df[self.df[self.id_col] == pid]
        
        features = p_df[self.feature_cols].values.astype(np.float32)
        
        times = p_df[self.time_col]
        time_diffs = (times - times.iloc[0]).dt.total_seconds() / (24 * 3600)
        time_diffs = time_diffs / self.time_scale_days
        time_diffs = time_diffs.values.astype(np.float32)
        
        label = float(p_df[self.label_col].max())
        
        return torch.tensor(features), torch.tensor(time_diffs), torch.tensor(label)

def stroke_collate_fn(batch):
    features, times, labels = zip(*batch)
    lengths = torch.tensor([len(f) for f in features])
    max_len = lengths.max().item()
    batch_size = len(features)
    num_features = features[0].shape[1]
    
    padded_features = torch.zeros(batch_size, max_len, num_features)
    padded_times = torch.zeros(batch_size, max_len)
    mask = torch.zeros(batch_size, max_len)
    
    for i in range(batch_size):
        seq_len = lengths[i].item()
        padded_features[i, :seq_len, :] = features[i]
        padded_times[i, :seq_len] = times[i]
        if seq_len < max_len:
            padded_times[i, seq_len:] = times[i][-1]
        mask[i, :seq_len] = 1.0
        
    labels = torch.tensor(labels)
    return padded_features, padded_times, mask, labels
