import torch
import torch.nn as nn

class FusionClassifier(nn.Module):
    def __init__(self, tab_backbone, text_backbone, config):
        super().__init__()
        self.tab = tab_backbone
        self.text = text_backbone
        self.strategy = config['fusion']['strategy']
        
        dim_tab = getattr(tab_backbone, 'output_dim', config['backbones']['tabular']['input_dim'])
        dim_text = getattr(text_backbone, 'output_dim', config['backbones']['text']['input_dim'])
        dim_fusion = config['fusion']['dim']                    # 128
        dropout = config['fusion']['dropout']
        
        # Projection layers để align dims (dùng chung cho gated & cross_attention)
        gate_dim = config['fusion'].get('gate_dim', 256)
        self.proj_tab = nn.Linear(dim_tab, gate_dim)
        self.proj_text = nn.Linear(dim_text, gate_dim)
        
        # Chọn fused_dim dựa trên strategy
        if self.strategy == "concatenation":
            fused_dim = dim_tab + dim_text  # 960
        elif self.strategy == "gated":
            self.gate_mlp = nn.Sequential(
                nn.Linear(gate_dim * 2, gate_dim),
                nn.ReLU(),
                nn.Linear(gate_dim, gate_dim),
                nn.Sigmoid()
            )
            fused_dim = gate_dim
        elif self.strategy == "cross_attention":
            num_heads = config['fusion'].get('num_attention_heads', 4)
            num_layers = config['fusion'].get('attention_layers', 2)
            self.cross_attn_layers = nn.ModuleList([
                CrossAttentionLayer(gate_dim, num_heads, dropout)
                for _ in range(num_layers)
            ])
            fused_dim = gate_dim * 2  # concat hai hướng
        else:
            raise ValueError(f"Unknown fusion strategy: {self.strategy}")
        
        # MLP head chung
        self.head = nn.Sequential(
            nn.Linear(fused_dim, dim_fusion),
            nn.LayerNorm(dim_fusion),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_fusion, 3)
        )

        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        
        print(f"   📊 Total params: {total_params:,}")
        print(f"   🔓 Trainable params: {trainable_params:,}")
        print(f"   🔒 Frozen params: {frozen_params:,}")

    def forward(self, batch):
        v_tab = self.tab(batch['tab_cont'], batch['tab_cat'])
        v_text = self.text(batch['text_input_ids'], batch['text_attention_mask'])
        
        if self.strategy != "concatenation":
            p_tab = self.proj_tab(v_tab)
            p_text = self.proj_text(v_text)
        
        if self.strategy == "concatenation":
            combined = torch.cat([v_tab, v_text], dim=1)
        elif self.strategy == "gated":
            gate_input = torch.cat([p_tab, p_text], dim=1)
            z = self.gate_mlp(gate_input)
            combined = z * p_tab + (1 - z) * p_text
        elif self.strategy == "cross_attention":
            # Treat as sequence length 1
            fused_tab = p_tab.unsqueeze(1)   # [B, 1, D]
            fused_text = p_text.unsqueeze(1) # [B, 1, D]
            
            for layer in self.cross_attn_layers:
                fused_tab = layer(fused_tab, fused_text)
                fused_text = layer(fused_text, fused_tab)
            
            combined = torch.cat([
                fused_tab.squeeze(1),
                fused_text.squeeze(1)
            ], dim=1)
        
        logits = self.head(combined)
        return logits


class FusionProbClassifier(nn.Module):
    """
    ✅ SỬA: Late fusion với MULTICLASS tabular probabilities (3 classes).
    """
    def __init__(self, text_backbone, config):
        super().__init__()
        self.text = text_backbone
        dim_text = getattr(text_backbone, 'output_dim', config['backbones']['text']['input_dim'])
        dim_fusion = config['fusion']['dim']
        dropout = config['fusion']['dropout']

        self.proj_text = nn.Linear(dim_text, dim_fusion)
        
        # ✅ SỬA: Input là dim_fusion + 3 (3 tabular probs)
        self.head = nn.Sequential(
            nn.LayerNorm(dim_fusion + 3),  # ← +3 for multiclass probs
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_fusion + 3, 3)  # ← Output 3 classes
        )

    def forward(self, batch):
        v_text = self.text(batch['text_input_ids'], batch['text_attention_mask'])
        t = self.proj_text(v_text)
        
        # ✅ SỬA: Concat 3 tabular probs
        tab_probs = torch.stack([
            batch['tab_prob_0'],
            batch['tab_prob_1'],
            batch['tab_prob_2']
        ], dim=1)  # [B, 3]
        
        combined = torch.cat([t, tab_probs], dim=1)  # [B, dim_fusion + 3]
        logits = self.head(combined)  # [B, 3]
        return logits


class FusionLeafClassifier(nn.Module):
    """
    Cross-Attention fusion between CatBoost Leaf Embeddings and Text Embeddings.
    """
    def __init__(self, leaf_backbone, text_backbone, config):
        super().__init__()
        self.leaf = leaf_backbone
        self.text = text_backbone

        dim_leaf = getattr(leaf_backbone, 'output_dim', config['backbones']['tabular']['embed_dim'])
        dim_text = getattr(text_backbone, 'output_dim', config['backbones']['text']['input_dim'])
        dim_fusion = config['fusion']['dim']
        dropout = config['fusion']['dropout']
        gate_dim = config['fusion'].get('gate_dim', 256)

        # Project both to same dimension
        self.proj_leaf = nn.Linear(dim_leaf, gate_dim)
        self.proj_text = nn.Linear(dim_text, gate_dim)

        # Cross-attention layers
        num_heads = config['fusion'].get('num_attention_heads', 4)
        num_layers = config['fusion'].get('attention_layers', 2)
        self.cross_attn_layers = nn.ModuleList([
            CrossAttentionLayer(gate_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # MLP head
        fused_dim = gate_dim * 2  # concat both directions
        self.head = nn.Sequential(
            nn.Linear(fused_dim, dim_fusion),
            nn.LayerNorm(dim_fusion),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_fusion, 3)
        )

    def forward(self, batch):
        # Get embeddings
        v_leaf = self.leaf(batch['leaf_indices'])  # [B, dim_leaf]
        v_text = self.text(batch['text_input_ids'], batch['text_attention_mask'])  # [B, dim_text]

        # Project to shared dimension
        p_leaf = self.proj_leaf(v_leaf)   # [B, gate_dim]
        p_text = self.proj_text(v_text)   # [B, gate_dim]

        # Cross-attention (treat as seq_len=1)
        fused_leaf = p_leaf.unsqueeze(1)   # [B, 1, gate_dim]
        fused_text = p_text.unsqueeze(1)   # [B, 1, gate_dim]

        for layer in self.cross_attn_layers:
            fused_leaf = layer(fused_leaf, fused_text)  # Leaf attends to Text
            fused_text = layer(fused_text, fused_leaf)  # Text attends to Leaf

        # Concat both
        combined = torch.cat([
            fused_leaf.squeeze(1),
            fused_text.squeeze(1)
        ], dim=1)  # [B, gate_dim * 2]

        return self.head(combined)
    

class CrossAttentionLayer(nn.Module):
    def __init__(self, dim, num_heads, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query, key_value):
        attn_output, _ = self.attn(query, key_value, key_value)
        return self.norm(query + self.dropout(attn_output))
