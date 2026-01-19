# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader, TensorDataset
# import numpy as np
# from sklearn.base import BaseEstimator, ClassifierMixin

# # Import riêng để tránh conflict
# try:
#     from tab_transformer_pytorch import FTTransformer
#     FTTRANSFORMER_AVAILABLE = True
# except:
#     FTTRANSFORMER_AVAILABLE = False

# class SimpleTabTransformer(nn.Module):
#     """
#     Simplified TabTransformer để tránh lỗi dimension mismatch
#     """
#     def __init__(self, categories, num_continuous, dim, depth, heads, dim_out, 
#                  attn_dropout=0.1, ff_dropout=0.1):
#         super().__init__()
#         self.num_categories = len(categories)
#         self.num_continuous = num_continuous
        
#         # Categorical embeddings
#         self.cat_embeds = nn.ModuleList([
#             nn.Embedding(num_cat, dim) for num_cat in categories
#         ])
        
#         # Continuous normalization
#         if num_continuous > 0:
#             self.cont_norm = nn.BatchNorm1d(num_continuous)
        
#         # Transformer Encoder
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=dim,
#             nhead=heads,
#             dim_feedforward=dim * 4,
#             dropout=ff_dropout,
#             activation='relu',
#             batch_first=True
#         )
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        
#         # Output MLP
#         total_features = self.num_categories * dim + num_continuous
#         self.mlp = nn.Sequential(
#             nn.Linear(total_features, dim * 4),
#             nn.ReLU(),
#             nn.Dropout(ff_dropout),
#             nn.Linear(dim * 4, dim * 2),
#             nn.ReLU(),
#             nn.Dropout(ff_dropout),
#             nn.Linear(dim * 2, dim_out)
#         )
        
#     def forward(self, x_categ, x_cont):
#         batch_size = x_categ.size(0)
        
#         # Embed categorical features
#         cat_embeds = []
#         for i, embed_layer in enumerate(self.cat_embeds):
#             cat_embeds.append(embed_layer(x_categ[:, i]))
        
#         # Stack embeddings: (batch, num_categories, dim)
#         cat_embeds = torch.stack(cat_embeds, dim=1)
        
#         # Apply transformer
#         cat_embeds = self.transformer(cat_embeds)
        
#         # Flatten categorical embeddings
#         cat_flat = cat_embeds.reshape(batch_size, -1)
        
#         # Normalize continuous features
#         if self.num_continuous > 0:
#             x_cont = self.cont_norm(x_cont)
#             # Concatenate
#             features = torch.cat([cat_flat, x_cont], dim=1)
#         else:
#             features = cat_flat
        
#         # Final prediction
#         return self.mlp(features)


# class PyTorchTabularWrapper(BaseEstimator, ClassifierMixin):
#     # CRITICAL: Explicitly declare this is a classifier
#     _estimator_type = "classifier"
    
#     def __init__(self, 
#                  model_name="TabTransformer",
#                  num_cont=0,
#                  cat_indices=None,
#                  dim=32,
#                  depth=3,
#                  heads=4,
#                  attn_dropout=0.1,
#                  ff_dropout=0.1,
#                  learning_rate=1e-3,
#                  batch_size=64,
#                  epochs=10,
#                  device=None,
#                  random_state=42):
        
#         self.model_name = model_name
#         self.num_cont = num_cont
#         self.cat_indices = cat_indices
#         self.dim = dim
#         self.depth = depth
#         self.heads = heads
#         self.attn_dropout = attn_dropout
#         self.ff_dropout = ff_dropout
#         self.learning_rate = learning_rate
#         self.batch_size = batch_size
#         self.epochs = epochs
#         self.random_state = random_state
        
#         # Force CPU
#         self.device = 'cpu'
        
#         self.model_ = None
#         self.classes_ = None
#         self.categories_ = None
#         self.n_classes_ = 2
    
#     def _more_tags(self):
#         """
#         CRITICAL FIX: Báo cho sklearn biết đây là classifier, không phải regressor
#         """
#         return {
#             'requires_y': True,
#             'poor_score': True,
#             '_xfail_checks': {
#                 'check_sample_weights_invariance': 'Not implemented',
#                 'check_estimators_fit_returns_self': 'fit returns self'
#             }
#         }
    
#     @property
#     def _sklearn_output_type(self):
#         """Another way to tell sklearn this is a classifier"""
#         return "classifier"

#     def _build_model(self):
#         """
#         Xây dựng model - dùng SimpleTabTransformer thay vì library version
#         """
#         if self.model_name == "TabTransformer":
#             return SimpleTabTransformer(
#                 categories=self.categories_,
#                 num_continuous=self.num_cont,
#                 dim=self.dim,
#                 depth=self.depth,
#                 heads=self.heads,
#                 dim_out=self.n_classes_,
#                 attn_dropout=self.attn_dropout,
#                 ff_dropout=self.ff_dropout
#             )
#         elif self.model_name == "FTTransformer":
#             if not FTTRANSFORMER_AVAILABLE:
#                 raise ValueError("FTTransformer not available. Install tab-transformer-pytorch")
            
#             return FTTransformer(
#                 categories=tuple(self.categories_),
#                 num_continuous=self.num_cont,
#                 dim=self.dim,
#                 depth=self.depth,
#                 heads=self.heads,
#                 dim_out=self.n_classes_,
#                 attn_dropout=self.attn_dropout,
#                 ff_dropout=self.ff_dropout
#             )
#         else:
#             raise ValueError(f"Unknown DL model: {self.model_name}")

#     def fit(self, X, y):
#         """
#         Train model
#         """
#         if torch.cuda.is_available():
#             torch.cuda.empty_cache()
            
#         # 1. Tách data
#         X_cont = X[:, :self.num_cont].astype(np.float32)
#         X_cat = X[:, self.num_cont:].astype(np.float32)

#         # 2. Xử lý categorical - đảm bảo không có giá trị âm
#         n_cat = X_cat.shape[1]
#         self.categories_ = []
#         X_cat_int = np.zeros_like(X_cat, dtype=np.int64)
        
#         for i in range(n_cat):
#             col_vals = X_cat[:, i]
            
#             # Shift giá trị về >= 0 nếu có giá trị âm
#             min_val = col_vals.min()
#             if min_val < 0:
#                 col_vals = col_vals - min_val
            
#             col_vals = np.clip(col_vals, 0, None).astype(np.int64)
#             X_cat_int[:, i] = col_vals
            
#             # Vocab size
#             vocab_size = int(col_vals.max()) + 1
#             self.categories_.append(vocab_size)
        
#         print(f"    [DEBUG] Num continuous: {self.num_cont}, Num categorical: {n_cat}")
#         print(f"    [DEBUG] Category vocab sizes: {self.categories_}")
        
#         # 3. Setup model - CRITICAL: Set classes_ BEFORE building model
#         self.classes_ = np.unique(y)
#         self.n_classes_ = len(self.classes_)
        
#         # CRITICAL FIX: Ensure classes_ is a proper numpy array
#         if not isinstance(self.classes_, np.ndarray):
#             self.classes_ = np.array(self.classes_)
        
#         torch.manual_seed(self.random_state)
#         self.model_ = self._build_model().to(self.device)
        
#         print(f"    [DEBUG] Model created: {self.model_name}, Classes: {self.classes_}")
        
#         # 4. Training setup
#         criterion = nn.CrossEntropyLoss()
#         optimizer = optim.AdamW(self.model_.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        
#         y_tensor = torch.tensor(y.values if hasattr(y, 'values') else y, dtype=torch.long)
        
#         dataset = TensorDataset(
#             torch.tensor(X_cat_int, dtype=torch.long),
#             torch.tensor(X_cont, dtype=torch.float32),
#             y_tensor
#         )
        
#         train_loader = DataLoader(
#             dataset, 
#             batch_size=self.batch_size, 
#             shuffle=True, 
#             num_workers=0,
#             drop_last=len(dataset) > self.batch_size  # Chỉ drop nếu đủ lớn
#         )
        
#         # 5. Training loop
#         self.model_.train()
#         for epoch in range(self.epochs):
#             epoch_loss = 0.0
#             n_batches = 0
            
#             for x_cat_batch, x_cont_batch, y_batch in train_loader:
#                 # Kiểm tra batch size
#                 if x_cat_batch.size(0) < 2:
#                     continue
                
#                 x_cat_batch = x_cat_batch.to(self.device)
#                 x_cont_batch = x_cont_batch.to(self.device)
#                 y_batch = y_batch.to(self.device)
                
#                 optimizer.zero_grad()
                
#                 try:
#                     output = self.model_(x_cat_batch, x_cont_batch)
#                     loss = criterion(output, y_batch)
#                     loss.backward()
                    
#                     # Gradient clipping
#                     torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=1.0)
                    
#                     optimizer.step()
                    
#                     epoch_loss += loss.item()
#                     n_batches += 1
                    
#                 except RuntimeError as e:
#                     print(f"    [ERROR] Batch error: {e}")
#                     print(f"    x_cat shape: {x_cat_batch.shape}, x_cont shape: {x_cont_batch.shape}")
#                     raise e
            
#             if (epoch + 1) % 5 == 0 and n_batches > 0:
#                 avg_loss = epoch_loss / n_batches
#                 print(f"    Epoch {epoch+1}/{self.epochs}, Loss: {avg_loss:.4f}")
        
#         # CRITICAL FIX: Mark as fitted for sklearn
#         self.n_features_in_ = X.shape[1]
        
#         return self

#     def predict_proba(self, X):
#         """
#         Predict probabilities
#         """
#         self.model_.eval()
        
#         # Validate input
#         if not hasattr(self, 'classes_'):
#             raise ValueError("Model not fitted yet")
        
#         X_cont = X[:, :self.num_cont].astype(np.float32)
#         X_cat = X[:, self.num_cont:].astype(np.float32)
        
#         # Xử lý categorical giống fit
#         n_cat = X_cat.shape[1]
#         X_cat_int = np.zeros_like(X_cat, dtype=np.int64)
        
#         for i in range(n_cat):
#             col_vals = X_cat[:, i]
#             min_val = col_vals.min()
#             if min_val < 0:
#                 col_vals = col_vals - min_val
#             col_vals = np.clip(col_vals, 0, None).astype(np.int64)
#             X_cat_int[:, i] = col_vals
        
#         dataset = TensorDataset(
#             torch.tensor(X_cat_int, dtype=torch.long),
#             torch.tensor(X_cont, dtype=torch.float32)
#         )
        
#         loader = DataLoader(
#             dataset, 
#             batch_size=self.batch_size * 2, 
#             shuffle=False, 
#             num_workers=0
#         )
        
#         probs = []
#         with torch.no_grad():
#             for x_cat_batch, x_cont_batch in loader:
#                 x_cat_batch = x_cat_batch.to(self.device)
#                 x_cont_batch = x_cont_batch.to(self.device)
                
#                 output = self.model_(x_cat_batch, x_cont_batch)
#                 prob = torch.softmax(output, dim=1)
#                 probs.append(prob.cpu().numpy())
        
#         result = np.concatenate(probs)
        
#         # CRITICAL: Validate output shape
#         assert result.shape[1] == len(self.classes_), \
#             f"predict_proba output shape mismatch: {result.shape[1]} vs {len(self.classes_)}"
        
#         return result

#     def predict(self, X):
#         """
#         Predict classes
#         """
#         probs = self.predict_proba(X)
#         return np.argmax(probs, axis=1)
    

# if __name__ == "__main__":
#     from sklearn.utils.estimator_checks import check_estimator
#     from sklearn.utils.validation import check_is_fitted
    
#     wrapper = PyTorchTabularWrapper(epochs=1, batch_size=32)
#     print(f"Estimator type: {wrapper._estimator_type}")
#     print(f"Is classifier: {hasattr(wrapper, 'predict_proba')}")
    
#     # Test with dummy data
#     import numpy as np
#     X = np.random.randn(100, 31)
#     y = np.random.randint(0, 2, 100)
    
#     wrapper.fit(X, y)
#     print(f"Classes after fit: {wrapper.classes_}")
#     print(f"Has n_features_in_: {hasattr(wrapper, 'n_features_in_')}")
    
#     proba = wrapper.predict_proba(X[:10])
#     print(f"Predict proba shape: {proba.shape}")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
import time

# Import riêng để tránh conflict
try:
    from tab_transformer_pytorch import FTTransformer
    FTTRANSFORMER_AVAILABLE = True
except:
    FTTRANSFORMER_AVAILABLE = False

class SimpleTabTransformer(nn.Module):
    """
    Simplified TabTransformer để tránh lỗi dimension mismatch
    """
    def __init__(self, categories, num_continuous, dim, depth, heads, dim_out, 
                 attn_dropout=0.1, ff_dropout=0.1):
        super().__init__()
        self.num_categories = len(categories)
        self.num_continuous = num_continuous
        
        # Categorical embeddings
        self.cat_embeds = nn.ModuleList([
            nn.Embedding(num_cat, dim) for num_cat in categories
        ])
        
        # Continuous normalization
        if num_continuous > 0:
            self.cont_norm = nn.BatchNorm1d(num_continuous)
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 4,
            dropout=ff_dropout,
            activation='relu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        
        # Output MLP
        total_features = self.num_categories * dim + num_continuous
        self.mlp = nn.Sequential(
            nn.Linear(total_features, dim * 4),
            nn.ReLU(),
            nn.Dropout(ff_dropout),
            nn.Linear(dim * 4, dim * 2),
            nn.ReLU(),
            nn.Dropout(ff_dropout),
            nn.Linear(dim * 2, dim_out)
        )
        
    def forward(self, x_categ, x_cont):
        batch_size = x_categ.size(0)
        
        # Embed categorical features
        cat_embeds = []
        for i, embed_layer in enumerate(self.cat_embeds):
            cat_embeds.append(embed_layer(x_categ[:, i]))
        
        # Stack embeddings: (batch, num_categories, dim)
        cat_embeds = torch.stack(cat_embeds, dim=1)
        
        # Apply transformer
        cat_embeds = self.transformer(cat_embeds)
        
        # Flatten categorical embeddings
        cat_flat = cat_embeds.reshape(batch_size, -1)
        
        # Normalize continuous features
        if self.num_continuous > 0:
            x_cont = self.cont_norm(x_cont)
            # Concatenate
            features = torch.cat([cat_flat, x_cont], dim=1)
        else:
            features = cat_flat
        
        # Final prediction
        return self.mlp(features)


class PyTorchTabularWrapper(BaseEstimator, ClassifierMixin):
    """
    ✅ OPTIMIZED VERSION:
    - GPU support with auto-detection
    - Early stopping
    - Learning rate scheduler
    - Progress tracking
    """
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
                 batch_size=64,
                 epochs=10,
                 device=None,
                 random_state=42,
                 early_stopping_patience=5,  # ← NEW
                 use_scheduler=True):         # ← NEW
        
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
        
        # ✅ AUTO DETECT GPU
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        self.model_ = None
        self.classes_ = None
        self.categories_ = None
        self.n_classes_ = 2
    
    def _more_tags(self):
        return {
            'requires_y': True,
            'poor_score': True,
            '_xfail_checks': {
                'check_sample_weights_invariance': 'Not implemented',
                'check_estimators_fit_returns_self': 'fit returns self'
            }
        }
    
    @property
    def _sklearn_output_type(self):
        return "classifier"

    def _build_model(self):
        if self.model_name == "TabTransformer":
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
                raise ValueError("FTTransformer not available. Install: pip install tab-transformer-pytorch")
            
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
        else:
            raise ValueError(f"Unknown DL model: {self.model_name}")

    def fit(self, X, y):
        """
        ✅ OPTIMIZED Training với GPU + Early Stopping
        """
        start_time = time.time()
        
        # GPU info
        if self.device == 'cuda':
            print(f"    🚀 Using GPU: {torch.cuda.get_device_name(0)}")
            torch.cuda.empty_cache()
        else:
            print(f"    💻 Using CPU")
            
        # 1. Tách data
        X_cont = X[:, :self.num_cont].astype(np.float32)
        X_cat = X[:, self.num_cont:].astype(np.float32)

        # 2. Xử lý categorical
        n_cat = X_cat.shape[1]
        self.categories_ = []
        X_cat_int = np.zeros_like(X_cat, dtype=np.int64)
        
        for i in range(n_cat):
            col_vals = X_cat[:, i]
            min_val = col_vals.min()
            if min_val < 0:
                col_vals = col_vals - min_val
            col_vals = np.clip(col_vals, 0, None).astype(np.int64)
            X_cat_int[:, i] = col_vals
            vocab_size = int(col_vals.max()) + 1
            self.categories_.append(vocab_size)
        
        print(f"    📊 Num continuous: {self.num_cont}, Num categorical: {n_cat}")
        print(f"    📚 Category vocab sizes: {self.categories_}")
        
        # 3. Setup model
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        
        if not isinstance(self.classes_, np.ndarray):
            self.classes_ = np.array(self.classes_)
        
        torch.manual_seed(self.random_state)
        self.model_ = self._build_model().to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model_.parameters())
        print(f"    🔧 Model: {self.model_name}, Total params: {total_params:,}")
        
        # 4. Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(
            self.model_.parameters(), 
            lr=self.learning_rate, 
            weight_decay=1e-5
        )
        
        # ✅ Learning Rate Scheduler
        scheduler = None
        if self.use_scheduler:
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=3
            )
        
        y_tensor = torch.tensor(y.values if hasattr(y, 'values') else y, dtype=torch.long)
        
        dataset = TensorDataset(
            torch.tensor(X_cat_int, dtype=torch.long),
            torch.tensor(X_cont, dtype=torch.float32),
            y_tensor
        )
        
        train_loader = DataLoader(
            dataset, 
            batch_size=self.batch_size, 
            shuffle=True, 
            num_workers=0,
            pin_memory=(self.device == 'cuda'),  # ← Speed up GPU transfer
            drop_last=len(dataset) > self.batch_size
        )
        
        # ✅ Early Stopping
        best_loss = float('inf')
        patience_counter = 0
        
        # 5. Training loop
        self.model_.train()
        print(f"    🎯 Training for max {self.epochs} epochs...")
        
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            n_batches = 0
            
            for x_cat_batch, x_cont_batch, y_batch in train_loader:
                if x_cat_batch.size(0) < 2:
                    continue
                
                # ✅ Move to GPU
                x_cat_batch = x_cat_batch.to(self.device, non_blocking=True)
                x_cont_batch = x_cont_batch.to(self.device, non_blocking=True)
                y_batch = y_batch.to(self.device, non_blocking=True)
                
                optimizer.zero_grad()
                
                try:
                    output = self.model_(x_cat_batch, x_cont_batch)
                    loss = criterion(output, y_batch)
                    loss.backward()
                    
                    torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=1.0)
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    n_batches += 1
                    
                except RuntimeError as e:
                    print(f"    ❌ Batch error: {e}")
                    raise e
            
            avg_loss = epoch_loss / n_batches if n_batches > 0 else 0
            
            # Update scheduler
            if scheduler is not None:
                scheduler.step(avg_loss)
            
            # ✅ Early Stopping Check
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Print progress
            if (epoch + 1) % 5 == 0 or patience_counter >= self.early_stopping_patience:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"    Epoch {epoch+1}/{self.epochs} | Loss: {avg_loss:.4f} | LR: {current_lr:.6f} | Patience: {patience_counter}/{self.early_stopping_patience}")
            
            # Stop if no improvement
            if patience_counter >= self.early_stopping_patience:
                print(f"    ⏹️  Early stopping at epoch {epoch+1}")
                break
        
        # Training time
        elapsed = time.time() - start_time
        print(f"    ⏱️  Training completed in {elapsed:.1f}s")
        
        # Mark as fitted
        self.n_features_in_ = X.shape[1]
        
        return self

    def predict_proba(self, X):
        """Predict probabilities"""
        self.model_.eval()
        
        if not hasattr(self, 'classes_'):
            raise ValueError("Model not fitted yet")
        
        X_cont = X[:, :self.num_cont].astype(np.float32)
        X_cat = X[:, self.num_cont:].astype(np.float32)
        
        # Xử lý categorical giống fit
        n_cat = X_cat.shape[1]
        X_cat_int = np.zeros_like(X_cat, dtype=np.int64)
        
        for i in range(n_cat):
            col_vals = X_cat[:, i]
            min_val = col_vals.min()
            if min_val < 0:
                col_vals = col_vals - min_val
            col_vals = np.clip(col_vals, 0, None).astype(np.int64)
            X_cat_int[:, i] = col_vals
        
        dataset = TensorDataset(
            torch.tensor(X_cat_int, dtype=torch.long),
            torch.tensor(X_cont, dtype=torch.float32)
        )
        
        loader = DataLoader(
            dataset, 
            batch_size=self.batch_size * 2, 
            shuffle=False, 
            num_workers=0,
            pin_memory=(self.device == 'cuda')
        )
        
        probs = []
        with torch.no_grad():
            for x_cat_batch, x_cont_batch in loader:
                x_cat_batch = x_cat_batch.to(self.device, non_blocking=True)
                x_cont_batch = x_cont_batch.to(self.device, non_blocking=True)
                
                output = self.model_(x_cat_batch, x_cont_batch)
                prob = torch.softmax(output, dim=1)
                probs.append(prob.cpu().numpy())
        
        result = np.concatenate(probs)
        
        assert result.shape[1] == len(self.classes_), \
            f"predict_proba output shape mismatch: {result.shape[1]} vs {len(self.classes_)}"
        
        return result

    def predict(self, X):
        """Predict classes"""
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


if __name__ == "__main__":
    print("=" * 60)
    print("GPU AVAILABILITY CHECK")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU device: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print("=" * 60)
    
    # Test with dummy data
    wrapper = PyTorchTabularWrapper(
        epochs=10, 
        batch_size=32,
        early_stopping_patience=3,
        use_scheduler=True
    )
    
    X = np.random.randn(1000, 31)
    y = np.random.randint(0, 2, 1000)
    
    wrapper.fit(X, y)
    proba = wrapper.predict_proba(X[:10])
    print(f"\n✅ Test passed! Predict proba shape: {proba.shape}")