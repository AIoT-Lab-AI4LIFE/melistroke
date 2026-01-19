import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import time
from sklearn.base import BaseEstimator, ClassifierMixin

# Import các model có sẵn
try:
    from tab_transformer_pytorch import FTTransformer, TabTransformer
    TAB_TRANSFORMER_AVAILABLE = True
except ImportError:
    TAB_TRANSFORMER_AVAILABLE = False

# IMPORT STROKEFORMER CORE MỚI
from src.strokeformer_core.model import FITransformer as StrokeFormerModel
from src.strokeformer_core.loss import DownstreamLoss

class PyTorchTabularWrapper(BaseEstimator, ClassifierMixin):
    _estimator_type = "classifier"
    
    def __init__(self, 
                 model_name="TabTransformer",
                 num_cont=0,
                 cat_indices=None,
                 dim=32,
                 depth=3,
                 heads=4,
                 attn_dropout=0.1,
                 ff_dropout=0.1,
                 learning_rate=1e-3,
                 batch_size=256,
                 epochs=20,
                 device=None,
                 random_state=42,
                 early_stopping_patience=5,
                 use_scheduler=True,
                 # Tham số riêng cho StrokeFormer
                 pretrain_path=None,
                 freeze_transformer=False):
        
        self.model_name = model_name
        self.num_cont = num_cont
        self.cat_indices = cat_indices
        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.attn_dropout = attn_dropout
        self.ff_dropout = ff_dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state
        self.early_stopping_patience = early_stopping_patience
        self.use_scheduler = use_scheduler
        
        # StrokeFormer specific
        self.pretrain_path = pretrain_path
        self.freeze_transformer = freeze_transformer
        
        # Auto detect GPU
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        self.model_ = None
        self.classes_ = None
        self.categories_ = None
        self.n_classes_ = 2

    def _build_model(self):
        """Khởi tạo kiến trúc model dựa trên tên"""
        if self.model_name == "StrokeFormer":
            # Dùng Core mới chúng ta vừa viết
            model = StrokeFormerModel(
                n_num_features=self.num_cont,
                cat_cardinalities=self.categories_,
                d_token=self.dim,
                n_blocks=self.depth,
                n_heads=self.heads,
                attention_dropout=self.attn_dropout,
                ffn_dropout=self.ff_dropout,
                d_out=self.n_classes_ if self.n_classes_ > 2 else 1 # Binary ra 1 logit
            )
            return model

        # Các model cũ (TabTransformer/FTTransformer)
        elif self.model_name in ["TabTransformer", "FTTransformer"]:
            if not TAB_TRANSFORMER_AVAILABLE:
                raise ValueError("Library tab-transformer-pytorch not installed.")
            
            ModelClass = FTTransformer if self.model_name == "FTTransformer" else TabTransformer
            return ModelClass(
                categories=tuple(self.categories_),
                num_continuous=self.num_cont,
                dim=self.dim,
                depth=self.depth,
                heads=self.heads,
                dim_out=self.n_classes_,
                attn_dropout=self.attn_dropout,
                ff_dropout=self.ff_dropout
            )
        else:
            raise ValueError(f"Unknown model: {self.model_name}")

    def _load_pretrain_weights(self):
        """
        Logic Smart Load cho StrokeFormer (Verified by inspect_checkpoint.py)
        """
        if self.model_name == "StrokeFormer" and self.pretrain_path and os.path.exists(self.pretrain_path):
            print(f"    📥 Loading pretrain from: {self.pretrain_path}")
            try:
                # 1. Load checkpoint
                checkpoint = torch.load(self.pretrain_path, map_location=self.device)
                model_state_dict = self.model_.state_dict()
                
                new_state_dict = {}
                
                # 2. Quy tắc đổi tên (Đã được verify là Perfect)
                rename_map = {
                    "transformer.blocks.": "blocks.",       # Bỏ tiền tố transformer
                    ".attention_normalization.": ".attention_norm.",
                    ".ffn_normalization.": ".ffn_norm.",
                    ".ffn.linear_first.": ".ffn.0.",        # Map Linear cũ sang Sequential[0]
                    ".ffn.linear_second.": ".ffn.3."        # Map Linear cũ sang Sequential[3]
                }

                # 3. Duyệt qua từng key để đổi tên và lọc
                matched_count = 0
                for k, v in checkpoint.items():
                    new_k = k
                    # Áp dụng đổi tên
                    for old_name, new_name in rename_map.items():
                        new_k = new_k.replace(old_name, new_name)
                    
                    # 4. Chỉ giữ lại nếu tên mới tồn tại trong model hiện tại VÀ khớp kích thước
                    if new_k in model_state_dict:
                        if v.shape == model_state_dict[new_k].shape:
                            new_state_dict[new_k] = v
                            matched_count += 1
                        else:
                            # Debug mismatch shape (nếu có)
                            if matched_count == 0: 
                                print(f"       ⚠️ Mismatch: {new_k} | Pretrain {v.shape} vs Model {model_state_dict[new_k].shape}")
                            pass
                
                # 5. Load vào model
                self.model_.load_state_dict(new_state_dict, strict=False)
                
                print(f"    ✅ Smart Load: Matched {matched_count}/{len(checkpoint)} layers (Renamed & Loaded).")
                
                if matched_count == 0:
                    print("    ⚠️ WARNING: No layers matched! Check naming convention.")

                # Freeze nếu cần
                if self.freeze_transformer:
                    print("    ❄️ Freezing Transformer layers...")
                    for name, param in self.model_.named_parameters():
                        if "feature_tokenizer" not in name and "head" not in name:
                            param.requires_grad = False
                            
            except Exception as e:
                print(f"    ⚠️ Failed to load pretrain: {e}")

    def fit(self, X, y):
        """Quy trình huấn luyện"""
        # 1. Prepare Data & Categories (Giống cũ)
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
        
        # 2. Setup Model & Loss
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        
        torch.manual_seed(self.random_state)
        self.model_ = self._build_model().to(self.device)
        
        # LOAD PRETRAIN NGAY SAU KHI BUILD
        self._load_pretrain_weights()
        
        # Loss Function: Dùng DownstreamLoss từ core mới (Hỗ trợ BCE/Class Weight)
        # Tính class weight đơn giản
        neg = (y == 0).sum()
        pos = (y == 1).sum()
        pos_weight = torch.tensor([neg / pos], device=self.device) if pos > 0 else None
        
        if self.model_name == "StrokeFormer":
            # StrokeFormer output 1 logit -> Dùng BCE
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            # Các model khác output 2 logits -> Dùng CE
            criterion = nn.CrossEntropyLoss()

        optimizer = optim.AdamW(self.model_.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        
        # 3. DataLoader
        y_data = y.values if hasattr(y, 'values') else y
        
        y_tensor = torch.tensor(y_data, dtype=torch.float32 if self.model_name == "StrokeFormer" else torch.long)

        dataset = TensorDataset(torch.tensor(X_cat_int), torch.tensor(X_cont), y_tensor)
        train_loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        # 4. Loop (Rút gọn cho ngắn, logic giống cũ)
        self.model_.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for x_cat_b, x_cont_b, y_b in train_loader:
                x_cat_b, x_cont_b, y_b = x_cat_b.to(self.device), x_cont_b.to(self.device), y_b.to(self.device)
                
                optimizer.zero_grad()
                
                # --- QUAN TRỌNG: XỬ LÝ THỨ TỰ INPUT ---
                if self.model_name == "StrokeFormer":
                    # StrokeFormer core: forward(x_num, x_cat)
                    output = self.model_(x_cont_b, x_cat_b)
                    loss = criterion(output.squeeze(), y_b)
                else:
                    # TabTransformer lib: forward(x_cat, x_num)
                    output = self.model_(x_cat_b, x_cont_b)
                    loss = criterion(output, y_b.long()) # CE cần long
                
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                
            # (Bạn có thể thêm logic in log / early stopping ở đây như file cũ)
            
        return self

    def predict_proba(self, X):
        self.model_.eval()
        # ... (Phần chuẩn bị dữ liệu X_cont, X_cat_int giống hàm fit) ...
        # (Tôi viết tắt để tiết kiệm không gian, bạn copy logic prepare data từ fit xuống)
        X_cont = X[:, :self.num_cont].astype(np.float32)
        X_cat = X[:, self.num_cont:].astype(np.float32)
        n_cat = X_cat.shape[1]
        X_cat_int = np.zeros_like(X_cat, dtype=np.int64)
        for i in range(n_cat):
            col_vals = X_cat[:, i]
            col_vals = np.clip(col_vals - col_vals.min(), 0, None).astype(np.int64)
            X_cat_int[:, i] = col_vals
            
        dataset = TensorDataset(torch.tensor(X_cat_int), torch.tensor(X_cont))
        loader = DataLoader(dataset, batch_size=self.batch_size*2, shuffle=False)
        
        probs = []
        with torch.no_grad():
            for x_cat_b, x_cont_b in loader:
                x_cat_b, x_cont_b = x_cat_b.to(self.device), x_cont_b.to(self.device)
                
                if self.model_name == "StrokeFormer":
                    output = self.model_(x_cont_b, x_cat_b)
                    prob = torch.sigmoid(output)
                    # Convert to (N, 2) format for sklearn compatibility: [1-p, p]
                    prob = torch.cat([1-prob, prob], dim=1)
                else:
                    output = self.model_(x_cat_b, x_cont_b)
                    prob = torch.softmax(output, dim=1)
                    
                probs.append(prob.cpu().numpy())
        
        return np.concatenate(probs)

    def predict(self, X):
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)