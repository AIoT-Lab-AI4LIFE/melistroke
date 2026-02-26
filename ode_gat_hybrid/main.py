import yaml
import torch
import pandas as pd
import numpy as np
import random
from torch.utils.data import DataLoader
import torch.optim as optim

from src.dataset import StrokeDataset, stroke_collate_fn
from src.graph_builder import build_adjacency_matrix
from src.models.hybrid_net import HybridStrokeModel
from src.losses import CompositeLoss
from src.trainer import Trainer

def main():
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    seed = int(config.get('seed', 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("Loading data...")
    df = pd.read_csv(config['data']['file_path'])
    
    if config['data']['label_col'] not in df.columns:
        print("Generating 'is_stroke_visit' label from 'icd_codes'...")
        df[config['data']['label_col']] = df['icd_codes'].fillna('').str.contains('I61|I62|I63|I64|D1802').astype(int)

    id_col = config['data']['id_col']
    feature_cols = config['data']['feature_cols']

    ids = df[id_col].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    split_idx = int(config['data']['train_split'] * len(ids))
    train_ids = set(ids[:split_idx])
    val_ids = set(ids[split_idx:])

    train_df = df[df[id_col].isin(train_ids)].copy()
    val_df = df[df[id_col].isin(val_ids)].copy()

    print("Building Adjacency Matrix (train split)...")
    adj_matrix = build_adjacency_matrix(train_df[feature_cols], threshold=config['data']['pearson_threshold'])
    adj_matrix = adj_matrix.to(device)

    train_dataset = StrokeDataset(train_df, config)
    val_dataset = StrokeDataset(val_df, config, stats=train_dataset.stats)

    train_loader = DataLoader(train_dataset, batch_size=config['data']['batch_size'], shuffle=True, collate_fn=stroke_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=config['data']['batch_size'], shuffle=False, collate_fn=stroke_collate_fn)

    num_features = len(feature_cols)
    model = HybridStrokeModel(config, num_features)
    model.adj_matrix = adj_matrix 

    criterion = CompositeLoss(lambda_1=config['loss']['lambda_1'], lambda_2=config['loss']['lambda_2'])
    optimizer = optim.AdamW(model.parameters(), lr=config['training']['learning_rate'], weight_decay=config['training']['weight_decay'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['training']['epochs'])

    print("\n🚀 BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH HYBRID NEURAL ODE + GAT")
    trainer = Trainer(model, train_loader, val_loader, criterion, optimizer, scheduler, device, config)
    trainer.fit()

if __name__ == "__main__":
    main()
