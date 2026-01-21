import torch
import torch.nn as nn
from typing import List, Optional, Tuple
from .layers import FeatureTokenizer, TransformerBlock, CLSToken

class FITransformer(nn.Module):
    """
    FITransformer cho Downstream Task (Classification).
    Sử dụng kiến trúc chuẩn: Tokenizer -> CLS -> Transformer -> CLS Output -> Head.
    """
    def __init__(
        self,
        n_num_features: int,
        cat_cardinalities: List[int],
        d_token: int = 192,
        n_blocks: int = 3,
        n_heads: int = 8,
        attention_dropout: float = 0.2,
        ffn_d_hidden: int = None,
        ffn_dropout: float = 0.1,
        d_out: int = 1
    ):
        super().__init__()
        
        if ffn_d_hidden is None:
            ffn_d_hidden = int(d_token * 4 / 3)

        # 1. Tokenizer
        self.feature_tokenizer = FeatureTokenizer(
            n_num_features=n_num_features,
            cat_cardinalities=cat_cardinalities,
            d_token=d_token
        )
        
        # 2. CLS Token
        self.cls_token = CLSToken(d_token)
        
        # 3. Backbone
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_token=d_token,
                n_heads=n_heads,
                dropout=attention_dropout,
                ffn_d_hidden=ffn_d_hidden,
                ffn_activation='ReGLU'
            ) for _ in range(n_blocks)
        ])
        
        # 4. Head
        self.head_norm = nn.LayerNorm(d_token)
        self.head_act = nn.ReLU()
        self.head_linear = nn.Linear(d_token, d_out)

    def forward(self, x_num: Optional[torch.Tensor], x_cat: Optional[torch.Tensor]) -> torch.Tensor:
        # Embed
        x = self.feature_tokenizer(x_num, x_cat)
        
        # Append CLS (ở cuối)
        x = self.cls_token(x) 

        # Transformer Layers
        for block in self.blocks:
            x = block(x)
            
        # Lấy CLS token (token cuối cùng) làm đại diện
        x_cls = x[:, -1, :] 
        
        # Head
        x = self.head_norm(x_cls)
        x = self.head_act(x)
        x = self.head_linear(x)
        
        return x


class Pretrain_FITransformer(nn.Module):
    """
    FITransformer cho Pretraining Task.
    Tuân thủ Paper Strokeformer (Fig 2 & Eq 12).
    """
    def __init__(
        self,
        n_num_features: int,
        cat_cardinalities: List[int],
        d_token: int = 192,
        n_blocks: int = 3,
        n_heads: int = 8,
        attention_dropout: float = 0.2,
        ffn_d_hidden: int = None
    ):
        super().__init__()
        
        if ffn_d_hidden is None:
            ffn_d_hidden = int(d_token * 4 / 3)

        self.feature_tokenizer = FeatureTokenizer(n_num_features, cat_cardinalities, d_token)
        
        # Trong Pretrain, Paper không nhắc rõ CLS, nhưng để đồng bộ với Finetune
        # ta vẫn có thể dùng. Tuy nhiên, logic Mean Pooling thường tốt hơn cho Reconstruction.
        # Ta giữ CLS token trong kiến trúc để load weight không bị lệch, 
        # nhưng luồng dữ liệu Pretrain sẽ dùng Mean Pooling trên các feature tokens.
        self.cls_token = CLSToken(d_token) 
        
        self.blocks = nn.ModuleList([
            TransformerBlock(d_token, n_heads, attention_dropout, ffn_d_hidden) 
            for _ in range(n_blocks)
        ])
        
        # --- PRETRAIN HEADS (Theo Paper) ---
        self.n_features = n_num_features + len(cat_cardinalities)
        
        # Task 1: Predict Mask (m_hat)
        # Input: Contextual Embedding Z (d_token) -> Output: Mask probs (n_features)
        self.predict_mask = nn.Linear(d_token, self.n_features)
        
        # Task 2: Reconstruct Features (X_hat)
        # Input: concat(Z, m_hat) -> Output: Reconstructed Values
        # Output dim bao gồm: n_num (giá trị thực) + sum(cardinalities) (logits cho category)
        self.output_dim = n_num_features + sum(cat_cardinalities)
        
        # Kích thước đầu vào Linear = d_token + n_features
        self.predict_reconstruct = nn.Linear(d_token + self.n_features, self.output_dim)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. Embed (X)
        x = self.feature_tokenizer(x_num, x_cat) # (B, N, D)
        
        # 2. Transformer Encoder
        # Lưu ý: Ta không append CLS token vào luồng xử lý Pretrain này 
        # để Z tập trung hoàn toàn vào features. (Hoặc nếu append thì phải slice bỏ ra).
        # Để đơn giản và khớp logic "Reconstruct feature from feature context", ta chạy transformer trên feature tokens.
        for block in self.blocks:
            x = block(x)
            
        # 3. Contextual Embedding (Z)
        # Theo Paper: Z là đại diện latent.
        # Ta dùng Mean Pooling dọc theo chiều features để thu được Z (B, D)
        z = x.mean(dim=1) 
        
        # 4. Task 1: Predict Mask (m_hat = g_m(Z))
        predicted_mask = self.predict_mask(z) # (B, N_features)
        
        # 5. Task 2: Reconstruct (X_hat = g_f(concat(Z, m_hat)))
        combined_input = torch.cat([z, predicted_mask], dim=1) # (B, D + N_features)
        reconstruct_feature = self.predict_reconstruct(combined_input) # (B, Output_dim)
        
        return reconstruct_feature, predicted_mask