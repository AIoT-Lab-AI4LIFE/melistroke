import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict, Union, Callable
from .functional import reglu, geglu

class NumericalFeatureTokenizer(nn.Module):
    def __init__(self, n_features: int, d_token: int, bias: bool = True, initialization: str = 'uniform'):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(n_features, d_token))
        self.bias = nn.Parameter(torch.Tensor(n_features, d_token)) if bias else None
        
        # Initialization
        d_sqrt_inv = 1 / math.sqrt(d_token)
        if initialization == 'uniform':
            nn.init.uniform_(self.weight, a=-d_sqrt_inv, b=d_sqrt_inv)
            if self.bias is not None:
                nn.init.uniform_(self.bias, a=-d_sqrt_inv, b=d_sqrt_inv)
        elif initialization == 'normal':
            nn.init.normal_(self.weight, std=d_sqrt_inv)
            if self.bias is not None:
                nn.init.normal_(self.bias, std=d_sqrt_inv)

    @property
    def n_tokens(self) -> int:
        return len(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.weight[None] * x[..., None]
        if self.bias is not None:
            x = x + self.bias[None]
        return x

class CategoricalFeatureTokenizer(nn.Module):
    def __init__(self, cardinalities: List[int], d_token: int, bias: bool = True, initialization: str = 'uniform'):
        super().__init__()
        self.cardinalities = cardinalities
        # Tính offset để gộp tất cả category vào 1 bảng embedding lớn
        category_offsets = torch.tensor([0] + cardinalities[:-1]).cumsum(0)
        self.register_buffer('category_offsets', category_offsets, persistent=False)
        
        self.embeddings = nn.Embedding(sum(cardinalities), d_token)
        self.bias = nn.Parameter(torch.Tensor(len(cardinalities), d_token)) if bias else None

        d_sqrt_inv = 1 / math.sqrt(d_token)
        if initialization == 'uniform':
            nn.init.uniform_(self.embeddings.weight, a=-d_sqrt_inv, b=d_sqrt_inv)
            if self.bias is not None:
                nn.init.uniform_(self.bias, a=-d_sqrt_inv, b=d_sqrt_inv)

    @property
    def n_tokens(self) -> int:
        return len(self.cardinalities)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(x + self.category_offsets[None])
        if self.bias is not None:
            x = x + self.bias[None]
        return x

class FeatureTokenizer(nn.Module):
    def __init__(self, n_num_features: int, cat_cardinalities: List[int], d_token: int):
        super().__init__()
        self.num_tokenizer = NumericalFeatureTokenizer(n_num_features, d_token) if n_num_features > 0 else None
        self.cat_tokenizer = CategoricalFeatureTokenizer(cat_cardinalities, d_token) if cat_cardinalities else None
        
        self.n_num_features = n_num_features
        self.cat_cardinalities = cat_cardinalities
        self.d_token = d_token

    def forward(self, x_num: Optional[torch.Tensor], x_cat: Optional[torch.Tensor]) -> torch.Tensor:
        tokens = []
        if self.num_tokenizer is not None and x_num is not None:
            tokens.append(self.num_tokenizer(x_num))
        if self.cat_tokenizer is not None and x_cat is not None:
            tokens.append(self.cat_tokenizer(x_cat))
        
        # Nối lại theo chiều features (dim=1)
        return torch.cat(tokens, dim=1) if len(tokens) > 1 else tokens[0]

class MultiheadAttention(nn.Module):
    def __init__(self, d_token: int, n_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        if n_heads > 1:
            assert d_token % n_heads == 0, 'd_token must be multiple of n_heads'
        
        self.W_q = nn.Linear(d_token, d_token, bias)
        self.W_k = nn.Linear(d_token, d_token, bias)
        self.W_v = nn.Linear(d_token, d_token, bias)
        self.W_out = nn.Linear(d_token, d_token, bias) if n_heads > 1 else None
        
        self.n_heads = n_heads
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        
        # Init weights (Kaiming Uniform)
        for m in [self.W_q, self.W_k, self.W_v]:
            nn.init.xavier_uniform_(m.weight, gain=1 / math.sqrt(2))
            if m.bias is not None: nn.init.zeros_(m.bias)
        if self.W_out is not None: nn.init.zeros_(self.W_out.bias)

    def _reshape(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_tokens, d = x.shape
        d_head = d // self.n_heads
        return x.reshape(batch_size, n_tokens, self.n_heads, d_head).transpose(1, 2).reshape(batch_size * self.n_heads, n_tokens, d_head)

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor) -> torch.Tensor:
        q, k, v = self.W_q(x_q), self.W_k(x_kv), self.W_v(x_kv)
        
        batch_size = len(q)
        d_head = k.shape[-1] // self.n_heads
        n_q_tokens = q.shape[1]

        q_ = self._reshape(q)
        k_ = self._reshape(k)
        v_ = self._reshape(v)

        attention_logits = q_ @ k_.transpose(1, 2) / math.sqrt(d_head)
        attention_probs = F.softmax(attention_logits, dim=-1)
        
        if self.dropout is not None:
            attention_probs = self.dropout(attention_probs)
            
        x = attention_probs @ v_
        x = x.reshape(batch_size, self.n_heads, n_q_tokens, d_head).transpose(1, 2).reshape(batch_size, n_q_tokens, -1)
        
        if self.W_out is not None:
            x = self.W_out(x)
            
        return x

class TransformerBlock(nn.Module):
    def __init__(self, d_token: int, n_heads: int, dropout: float, ffn_d_hidden: int, ffn_activation: str = 'ReGLU'):
        super().__init__()
        self.attention = MultiheadAttention(d_token, n_heads, dropout)
        self.attention_norm = nn.LayerNorm(d_token)
        self.attention_dropout = nn.Dropout(dropout)
        
        # FFN
        if ffn_activation == 'ReGLU':
            activation_fn = reglu
            d_hidden_in = ffn_d_hidden * 2
        elif ffn_activation == 'GEGLU':
            activation_fn = geglu
            d_hidden_in = ffn_d_hidden * 2
        else:
            activation_fn = F.relu
            d_hidden_in = ffn_d_hidden

        self.ffn = nn.Sequential(
            nn.Linear(d_token, d_hidden_in),
            _ActivationWrapper(activation_fn),
            nn.Dropout(dropout),
            nn.Linear(ffn_d_hidden, d_token)
        )
        self.ffn_norm = nn.LayerNorm(d_token)
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-normalization (Chuẩn hiện đại)
        # 1. Attention Block
        x_residual = x
        x_norm = self.attention_norm(x)
        x_attn = self.attention(x_norm, x_norm)
        x = x_residual + self.attention_dropout(x_attn)
        
        # 2. FFN Block
        x_residual = x
        x_norm = self.ffn_norm(x)
        x_ffn = self.ffn(x_norm)
        x = x_residual + self.ffn_dropout(x_ffn)
        
        return x

class CLSToken(nn.Module):
    def __init__(self, d_token: int):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(d_token))
        nn.init.uniform_(self.weight, a=-1/math.sqrt(d_token), b=1/math.sqrt(d_token))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Append CLS token to the end
        batch_size = x.size(0)
        cls_tokens = self.weight.view(1, 1, -1).expand(batch_size, 1, -1)
        return torch.cat([x, cls_tokens], dim=1)

# Helper class để bọc activation function trong Sequential
class _ActivationWrapper(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
    def forward(self, x):
        return self.fn(x)