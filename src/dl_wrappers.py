import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import time
import copy
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split

# Import available models
try:
    from tab_transformer_pytorch import FTTransformer
    FTTRANSFORMER_AVAILABLE = True
except ImportError:
    FTTRANSFORMER_AVAILABLE = False

# Import StrokeFormer Core
from src.strokeformer_core.model import FITransformer as StrokeFormerModel

# --- Custom SimpleTabTransformer for stability ---
class SimpleTabTransformer(nn.Module):
    def __init__(self, categories, num_continuous, dim, depth, heads, dim_out, attn_dropout, ff_dropout):
        super().__init__()
        self.num_categories = len(categories)
        self.num_continuous = num_continuous
        
        # Embeddings
        self.cat_embeds = nn.ModuleList([
            nn.Embedding(c, dim) for c in categories
        ])
        
        # Continuous normalization
        if num_continuous > 0:
            self.cont_norm = nn.LayerNorm(num_continuous)
            
        # Transformer
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=dim*4, dropout=attn_dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth)
        
        # MLP
        input_dim = len(categories) * dim + num_continuous
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, dim * 2),
            nn.ReLU(),
            nn.Dropout(ff_dropout),
            nn.Linear(dim * 2, dim_out)
        )
        
    def forward(self, x_cat, x_cont):
        # Embed Cats
        embeddings = []
        for i, layer in enumerate(self.cat_embeds):
            embeddings.append(layer(x_cat[:, i]))
        x = torch.stack(embeddings, dim=1) # (B, N_cat, D)
        
        # Transformer
        x = self.transformer(x)
        x = x.flatten(1) # (B, N_cat * D)
        
        # Concat Cont
        if self.num_continuous > 0:
            x_c = self.cont_norm(x_cont)
            x = torch.cat([x, x_c], dim=1)
            
        return self.mlp(x)

class SimpleTabMLP(nn.Module):
    def __init__(self, categories, num_continuous, emb_dim, hidden_dims, dim_out, dropout):
        super().__init__()
        self.num_categories = len(categories)
        self.num_continuous = num_continuous

        self.cat_embeds = nn.ModuleList([
            nn.Embedding(c, emb_dim) for c in categories
        ])

        input_dim = len(categories) * emb_dim + num_continuous
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, dim_out))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_cat, x_cont):
        features = []

        if self.num_categories > 0:
            cat_embeddings = [layer(x_cat[:, i]) for i, layer in enumerate(self.cat_embeds)]
            features.append(torch.cat(cat_embeddings, dim=1))

        if self.num_continuous > 0:
            features.append(x_cont)

        x = torch.cat(features, dim=1)
        return self.mlp(x)

# --- MAIN WRAPPER ---
class PyTorchTabularWrapper(BaseEstimator, ClassifierMixin):
    _estimator_type = "classifier"
    
    def __init__(self, 
                 model_name="TabTransformer",
                 num_cont=0,
                 cat_indices=None,
                 dim=32,
                 depth=3,
                 heads=4,
                 hidden_dims=None,
                 attn_dropout=0.1,
                 ff_dropout=0.1,
                 learning_rate=1e-3,
                 batch_size=256,
                 epochs=20,
                 device=None,
                 random_state=42,
                 early_stopping_patience=5,
                 use_scheduler=True,
                 val_split_ratio=0.125, 
                 pretrain_path=None,
                 freeze_transformer=False,
                 **kwargs): 
        
        self.model_name = model_name
        self.num_cont = num_cont
        self.cat_indices = cat_indices
        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.hidden_dims = list(hidden_dims) if hidden_dims is not None else [256, 128]
        self.attn_dropout = attn_dropout
        self.ff_dropout = ff_dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state
        self.early_stopping_patience = early_stopping_patience
        self.use_scheduler = use_scheduler
        self.val_split = val_split_ratio
        self.pretrain_path = pretrain_path
        self.freeze_transformer = freeze_transformer
        
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        self.model_ = None
        self.classes_ = None
        self.categories_ = None
        self.n_classes_ = 2

    def _build_model(self):
        if self.model_name == "StrokeFormer":
            return StrokeFormerModel(
                n_num_features=self.num_cont,
                cat_cardinalities=self.categories_,
                d_token=self.dim,
                n_blocks=self.depth,
                n_heads=self.heads,
                attention_dropout=self.attn_dropout,
                ffn_dropout=self.ff_dropout,
                d_out=1
            )

        elif self.model_name == "TabTransformer":
            # Use custom implementation for stability
            return SimpleTabTransformer(
                categories=self.categories_,
                num_continuous=self.num_cont,
                dim=self.dim,
                depth=self.depth,
                heads=self.heads,
                dim_out=self.n_classes_,
                attn_dropout=self.attn_dropout,
                ff_dropout=self.ff_dropout
            )
            
        elif self.model_name == "FTTransformer":
            if not FTTRANSFORMER_AVAILABLE:
                raise ValueError("Library tab-transformer-pytorch not installed.")
            return FTTransformer(
                categories=tuple(self.categories_),
                num_continuous=self.num_cont,
                dim=self.dim,
                depth=self.depth,
                heads=self.heads,
                dim_out=self.n_classes_,
                attn_dropout=self.attn_dropout,
                ff_dropout=self.ff_dropout
            )
        elif self.model_name == "MLP":
            return SimpleTabMLP(
                categories=self.categories_,
                num_continuous=self.num_cont,
                emb_dim=self.dim,
                hidden_dims=self.hidden_dims,
                dim_out=self.n_classes_,
                dropout=self.ff_dropout
            )
        else:
            raise ValueError(f"Unknown model: {self.model_name}")

    def _load_pretrain_weights(self):
        if self.model_name == "StrokeFormer" and self.pretrain_path and os.path.exists(self.pretrain_path):
            print(f"    📥 Loading pretrain from: {self.pretrain_path}")
            try:
                checkpoint = torch.load(self.pretrain_path, map_location=self.device)
                model_state_dict = self.model_.state_dict()
                new_state_dict = {}
                rename_map = {
                    "transformer.blocks.": "blocks.", ".attention_normalization.": ".attention_norm.",
                    ".ffn_normalization.": ".ffn_norm.", ".ffn.linear_first.": ".ffn.0.", ".ffn.linear_second.": ".ffn.3."
                }
                for k, v in checkpoint.items():
                    new_k = k
                    for old, new in rename_map.items(): new_k = new_k.replace(old, new)
                    if new_k in model_state_dict and v.shape == model_state_dict[new_k].shape:
                        new_state_dict[new_k] = v
                
                self.model_.load_state_dict(new_state_dict, strict=False)
                print(f"    ✅ Smart Load: Matched {len(new_state_dict)} layers.")
            except Exception as e:
                print(f"    ⚠️ Failed to load pretrain: {e}")

    def fit(self, X, y):
        # 1. Prepare Data
        X_cont = X[:, :self.num_cont].astype(np.float32)
        X_cat = X[:, self.num_cont:].astype(np.float32)

        n_cat = X_cat.shape[1]
        self.categories_ = []
        X_cat_int = np.zeros_like(X_cat, dtype=np.int64)
        
        for i in range(n_cat):
            col_vals = X_cat[:, i]
            col_vals = np.clip(col_vals - col_vals.min(), 0, None).astype(np.int64)
            X_cat_int[:, i] = col_vals
            self.categories_.append(int(col_vals.max()) + 1)
        
        # 2. Setup Model
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        
        torch.manual_seed(self.random_state)
        self.model_ = self._build_model().to(self.device)
        self._load_pretrain_weights()
        
        # 3. Split
        y_data = y.values if hasattr(y, 'values') else y
        
        X_cont_t, X_cont_v, X_cat_t, X_cat_v, y_t, y_v = train_test_split(
            X_cont, X_cat_int, y_data, test_size=self.val_split, 
            random_state=self.random_state, stratify=y_data
        )

        # Loss Function Setup
        neg = (y_t == 0).sum()
        pos = (y_t == 1).sum()
        
        if self.model_name == "StrokeFormer":
            # Explicitly cast to float32
            pos_weight = torch.tensor([neg / pos], device=self.device, dtype=torch.float32) if pos > 0 else None
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            # Explicitly cast to float32
            weight = torch.tensor([1.0, neg/pos], device=self.device, dtype=torch.float32) if pos > 0 else None
            criterion = nn.CrossEntropyLoss(weight=weight)

        optimizer = optim.AdamW(self.model_.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        
        # 4. DataLoader
        label_type = torch.float32 if self.model_name == "StrokeFormer" else torch.long
        
        # Explicitly create tensors with correct types
        train_ds = TensorDataset(
            torch.tensor(X_cat_t, dtype=torch.long), 
            torch.tensor(X_cont_t, dtype=torch.float32), 
            torch.tensor(y_t, dtype=label_type)
        )
        val_ds = TensorDataset(
            torch.tensor(X_cat_v, dtype=torch.long), 
            torch.tensor(X_cont_v, dtype=torch.float32), 
            torch.tensor(y_v, dtype=label_type)
        )
        
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size*2, shuffle=False)
        
        # 5. Training Loop
        best_loss = float('inf')
        patience_counter = 0
        best_weights = None
        
        print(f"    🚀 Training {self.model_name}: Train={len(y_t)}, Val={len(y_v)}")

        for epoch in range(self.epochs):
            self.model_.train()
            for x_cat_b, x_cont_b, y_b in train_loader:
                x_cat_b, x_cont_b, y_b = x_cat_b.to(self.device), x_cont_b.to(self.device), y_b.to(self.device)
                
                optimizer.zero_grad()
                
                if self.model_name == "StrokeFormer":
                    output = self.model_(x_cont_b, x_cat_b)
                    loss = criterion(output.squeeze(), y_b)
                else:
                    output = self.model_(x_cat_b, x_cont_b)
                    loss = criterion(output, y_b)
                
                loss.backward()
                optimizer.step()
            
            # Validation
            self.model_.eval()
            val_loss = 0
            with torch.no_grad():
                for x_cat_b, x_cont_b, y_b in val_loader:
                    x_cat_b, x_cont_b, y_b = x_cat_b.to(self.device), x_cont_b.to(self.device), y_b.to(self.device)
                    if self.model_name == "StrokeFormer":
                        out = self.model_(x_cont_b, x_cat_b)
                        val_loss += criterion(out.squeeze(), y_b).item() * len(y_b)
                    else:
                        out = self.model_(x_cat_b, x_cont_b)
                        val_loss += criterion(out, y_b).item() * len(y_b)
            
            val_loss /= len(y_v)

            # Early Stopping
            if val_loss < best_loss:
                best_loss = val_loss
                best_weights = copy.deepcopy(self.model_.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    break
            
        if best_weights:
            self.model_.load_state_dict(best_weights)
            
        return self

    def predict_proba(self, X):
        self.model_.eval()
        X_cont = X[:, :self.num_cont].astype(np.float32)
        X_cat = X[:, self.num_cont:].astype(np.float32)
        X_cat_int = np.zeros_like(X_cat, dtype=np.int64)
        for i in range(X_cat.shape[1]):
            X_cat_int[:, i] = np.clip(X_cat[:, i] - X_cat[:, i].min(), 0, None).astype(np.int64)
            
        dataset = TensorDataset(torch.tensor(X_cat_int), torch.tensor(X_cont))
        loader = DataLoader(dataset, batch_size=self.batch_size*2, shuffle=False)
        
        probs = []
        with torch.no_grad():
            for x_cat_b, x_cont_b in loader:
                x_cat_b, x_cont_b = x_cat_b.to(self.device), x_cont_b.to(self.device)
                
                if self.model_name == "StrokeFormer":
                    output = self.model_(x_cont_b, x_cat_b)
                    prob = torch.sigmoid(output)
                    prob = torch.cat([1-prob, prob], dim=1)
                else:
                    output = self.model_(x_cat_b, x_cont_b)
                    prob = torch.softmax(output, dim=1)
                    
                probs.append(prob.cpu().numpy())
        
        return np.concatenate(probs)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
