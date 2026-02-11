import torch
import torch.nn as nn
import joblib
import os
import numpy as np
from src.strokeformer_core.model import FITransformer
from src.text.model_factory import TextModelFactory

class BackboneFactory:
    @staticmethod
    def get_tabular(config, fold_id):
        type_name = config['backbones']['tabular']['type']
        if type_name == "StrokeFormer":
            return StrokeFormerBackbone(config, fold_id)
        if type_name == "CatBoostLeaf":
            return CatBoostLeafBackbone(config, fold_id)
        raise ValueError(f"Unknown Tabular Backbone: {type_name}")

    @staticmethod
    def get_text(config, fold_id):
        type_name = config['backbones']['text']['type']
        if type_name == "ClinicalBERT":
            return ClinicalBertBackbone(config, fold_id)
        if type_name == "ClinicalLongformer":
            return ClinicalLongformerBackbone(config, fold_id)
        if type_name == "ClinicalModernBERT":
            return ClinicalModernBertBackbone(config, fold_id)
        if type_name == "BioClinicalModernBERT":
            return BioClinicalModernBertBackbone(config, fold_id)
        if type_name == "GatorTron":
            return GatorTronBackbone(config, fold_id)
        raise ValueError(f"Unknown Text Backbone: {type_name}")

class StrokeFormerBackbone(nn.Module):
    def __init__(self, config, fold_id):
        super().__init__()
        model_dir = config['backbones']['tabular']['checkpoint_dir']
        # Tìm file joblib
        path = os.path.join(model_dir, f"StrokeFormer_fold{fold_id}.joblib")
        if not os.path.exists(path):
             path = os.path.join(model_dir, "StrokeFormer.joblib")
        
        print(f"   [Backbone] Loading Tabular: {path}")
        self._load_from_joblib(path)
        self.output_dim = config['backbones']['tabular']['input_dim']
        
        if config['backbones']['tabular']['freeze']:
            for p in self.model.parameters(): p.requires_grad = False
            self.model.eval()

    def _load_from_joblib(self, path):
        pipeline = joblib.load(path)
        wrapper = pipeline.named_steps['clf']
        
        # ✅ SỬA: Thêm n_classes parameter (lấy từ model đã train)
        # Wrapper.model_ chứa model gốc, kiểm tra output dim của head
        if hasattr(wrapper, 'n_classes_'):
            n_classes = wrapper.n_classes_
        elif hasattr(wrapper.model_, 'head_linear'):
            # Infer từ weight shape của head
            n_classes = wrapper.model_.head_linear.weight.shape[0]
        else:
            # Fallback: Assume multiclass 3
            n_classes = 3
        
        # Khởi tạo lại model FITransformer với đúng n_classes
        self.model = FITransformer(
            n_num_features=wrapper.num_cont,
            cat_cardinalities=wrapper.categories_,
            d_token=wrapper.dim,
            n_blocks=wrapper.depth,
            n_heads=wrapper.heads,
            attention_dropout=wrapper.attn_dropout,
            ffn_dropout=wrapper.ff_dropout,
            d_out=n_classes  # ← THÊM DÒNG NÀY
        )
        
        # Load state dict
        self.model.load_state_dict(wrapper.model_.state_dict())
        
        # Monkey Patch để lấy embedding (bỏ qua head)
        self.model.forward = self._forward_features.__get__(self.model, FITransformer)

    @staticmethod
    def _forward_features(self, x_num, x_cat):
        x = self.feature_tokenizer(x_num, x_cat)
        x = self.cls_token(x) 
        for block in self.blocks: x = block(x)
        # Trả về CLS token (token cuối cùng)
        return x[:, -1, :] 

    def forward(self, x_cont, x_cat):
        return self.model(x_cont, x_cat)

class ClinicalBertBackbone(nn.Module):
    def __init__(self, config, fold_id):
        super().__init__()
        text_cfg = config['backbones']['text']
        model_dir = text_cfg.get('checkpoint_dir')
        path = os.path.join(model_dir, f"best_fold_{fold_id}.pth") if model_dir else None
        
        if path and os.path.exists(path):
            print(f"   [Backbone] Loading Text: {path}")
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            self.model = TextModelFactory.create_model(ckpt['config'])
            self.model.load_state_dict(ckpt['model_state_dict'])
        else:
            hf_name = text_cfg.get('hf_checkpoint', 'emilyalsentzer/Bio_ClinicalBERT')
            dropout = text_cfg.get('dropout', 0.1)
            print(f"   [Backbone] Loading HF Text: {hf_name}")
            exp_cfg = {
                'model_arch': 'bert',
                'checkpoint': hf_name,
                'dropout_rate': dropout
            }
            self.model = TextModelFactory.create_model(exp_cfg)
        
        if text_cfg.get('freeze', True):
            for p in self.model.backbone.parameters(): p.requires_grad = False
            self.model.eval()
        self.output_dim = getattr(self.model.config, 'hidden_size', text_cfg.get('input_dim', 768))

    def forward(self, input_ids, attention_mask):
        outputs = self.model.backbone(input_ids, attention_mask)
        # Smart Pooling
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            return outputs.pooler_output
        return outputs.last_hidden_state[:, 0, :]


class ClinicalLongformerBackbone(nn.Module):
    """
    Load pretrained Clinical-Longformer from HuggingFace (no text-only finetune required).
    Falls back to local checkpoint if provided.
    """
    def __init__(self, config, fold_id):
        super().__init__()
        text_cfg = config['backbones']['text']
        ckpt_dir = text_cfg.get('checkpoint_dir')
        hf_name = text_cfg.get('hf_checkpoint', 'yikuan8/Clinical-Longformer')
        dropout = text_cfg.get('dropout', 0.1)

        path = os.path.join(ckpt_dir, f"best_fold_{fold_id}.pth") if ckpt_dir else None

        if path and os.path.exists(path):
            print(f"   [Backbone] Loading Text checkpoint: {path}")
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            self.model = TextModelFactory.create_model(ckpt['config'])
            self.model.load_state_dict(ckpt['model_state_dict'])
        else:
            print(f"   [Backbone] Loading HF Text: {hf_name}")
            exp_cfg = {
                'model_arch': 'longformer',
                'checkpoint': hf_name,
                'dropout_rate': dropout
            }
            self.model = TextModelFactory.create_model(exp_cfg)
        
        if text_cfg.get('freeze', True):
            for p in self.model.backbone.parameters(): p.requires_grad = False
            self.model.eval()
        self.output_dim = getattr(self.model.config, 'hidden_size', text_cfg.get('input_dim', 768))

    def forward(self, input_ids, attention_mask):
        # Dùng global attention mask cho token CLS
        global_attention_mask = torch.zeros_like(input_ids)
        global_attention_mask[:, 0] = 1
        
        outputs = self.model.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask
        )
        pooled_output = outputs.last_hidden_state[:, 0, :]
        return pooled_output


class ClinicalModernBertBackbone(nn.Module):
    """
    Load pretrained Clinical ModernBERT from HF or optional finetuned checkpoint.
    """
    def __init__(self, config, fold_id):
        super().__init__()
        text_cfg = config['backbones']['text']
        ckpt_dir = text_cfg.get('checkpoint_dir')
        hf_name = text_cfg.get('hf_checkpoint', 'Simonlee711/Clinical_ModernBERT')
        dropout = text_cfg.get('dropout', 0.1)

        path = os.path.join(ckpt_dir, f"best_fold_{fold_id}.pth") if ckpt_dir else None
        if path and os.path.exists(path):
            print(f"   [Backbone] Loading Text checkpoint: {path}")
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            self.model = TextModelFactory.create_model(ckpt['config'])
            self.model.load_state_dict(ckpt['model_state_dict'])
        else:
            print(f"   [Backbone] Loading HF Text: {hf_name}")
            exp_cfg = {
                'model_arch': 'bert',  # ModernBERT follows bert interface
                'checkpoint': hf_name,
                'dropout_rate': dropout
            }
            self.model = TextModelFactory.create_model(exp_cfg)

        if text_cfg.get('freeze', True):
            for p in self.model.backbone.parameters():
                p.requires_grad = False
            self.model.backbone.eval()
            print(f"   🔒 Text backbone frozen ({self.model.checkpoint_name})")

        self.output_dim = getattr(self.model.config, 'hidden_size', text_cfg.get('input_dim', 768))

    def forward(self, input_ids, attention_mask):
        outputs = self.model.backbone(input_ids, attention_mask)
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            return outputs.pooler_output
        return outputs.last_hidden_state[:, 0, :]


class BioClinicalModernBertBackbone(nn.Module):
    """
    BioClinical-ModernBERT (base) pretrained on clinical corpora (incl. MIMIC).
    """
    def __init__(self, config, fold_id):
        super().__init__()
        text_cfg = config['backbones']['text']
        ckpt_dir = text_cfg.get('checkpoint_dir')
        hf_name = text_cfg.get('hf_checkpoint', 'thomas-sounack/BioClinical-ModernBERT-base')
        dropout = text_cfg.get('dropout', 0.1)

        path = os.path.join(ckpt_dir, f"best_fold_{fold_id}.pth") if ckpt_dir else None
        if path and os.path.exists(path):
            print(f"   [Backbone] Loading Text checkpoint: {path}")
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            self.model = TextModelFactory.create_model(ckpt['config'])
            self.model.load_state_dict(ckpt['model_state_dict'])
        else:
            print(f"   [Backbone] Loading HF Text: {hf_name}")
            exp_cfg = {
                'model_arch': 'bert',  # ModernBERT keeps BERT interface
                'checkpoint': hf_name,
                'dropout_rate': dropout
            }
            self.model = TextModelFactory.create_model(exp_cfg)

        if text_cfg.get('freeze', True):
            for p in self.model.backbone.parameters(): p.requires_grad = False
            self.model.eval()
        self.output_dim = getattr(self.model.config, 'hidden_size', text_cfg.get('input_dim', 768))

    def forward(self, input_ids, attention_mask):
        outputs = self.model.backbone(input_ids, attention_mask)
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            return outputs.pooler_output
        return outputs.last_hidden_state[:, 0, :]


class GatorTronBackbone(nn.Module):
    """
    GatorTron base (2k context). Uses HF checkpoint; optional local finetuned checkpoint.
    """
    def __init__(self, config, fold_id):
        super().__init__()
        text_cfg = config['backbones']['text']
        ckpt_dir = text_cfg.get('checkpoint_dir')
        hf_name = text_cfg.get('hf_checkpoint', 'UFNLP/gatortron-base-2k')
        dropout = text_cfg.get('dropout', 0.1)

        path = os.path.join(ckpt_dir, f"best_fold_{fold_id}.pth") if ckpt_dir else None
        if path and os.path.exists(path):
            print(f"   [Backbone] Loading Text checkpoint: {path}")
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            self.model = TextModelFactory.create_model(ckpt['config'])
            self.model.load_state_dict(ckpt['model_state_dict'])
        else:
            print(f"   [Backbone] Loading HF Text: {hf_name}")
            exp_cfg = {
                'model_arch': 'bert',  # GatorTron compatible with BERT interface via AutoModel
                'checkpoint': hf_name,
                'dropout_rate': dropout
            }
            self.model = TextModelFactory.create_model(exp_cfg)

        if text_cfg.get('freeze', True):
            for p in self.model.backbone.parameters(): p.requires_grad = False
            self.model.eval()
        self.output_dim = getattr(self.model.config, 'hidden_size', text_cfg.get('input_dim', 768))

    def forward(self, input_ids, attention_mask):
        outputs = self.model.backbone(input_ids, attention_mask)
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            return outputs.pooler_output
        return outputs.last_hidden_state[:, 0, :]


class CatBoostLeafBackbone(nn.Module):
    """
    ✅ SỬA: Hỗ trợ cả CatBoost và XGBoost
    """
    def __init__(self, config, fold_id):
        super().__init__()
        tab_cfg = config['backbones']['tabular']
        model_dir = tab_cfg['checkpoint_dir']
        model_name = tab_cfg.get('model_name', 'CatBoost')

        path = os.path.join(model_dir, f"{model_name}_fold{fold_id}.joblib")
        if not os.path.exists(path):
            path = os.path.join(model_dir, f"{model_name}.joblib")

        print(f"   [Backbone] Loading {model_name} for leaf extraction: {path}")
        self.pipeline = joblib.load(path)
        self.model = self.pipeline.named_steps['clf']

        # ✅ SỬA: Auto-detect model type và lấy tree info
        if hasattr(self.model, 'tree_count_'):
            # CatBoost
            self.model_type = 'catboost'
            self.n_trees = self.model.tree_count_
            self.max_leaves = 2 ** self.model.get_param('depth')
        elif hasattr(self.model, 'n_estimators'):
            # XGBoost hoặc LightGBM
            self.model_type = 'xgboost'
            
            # ✅ SỬA: XGBoost multiclass tạo n_estimators × n_classes trees
            n_classes = getattr(self.model, 'n_classes_', 3)  # Default 3 nếu không có
            self.n_trees = self.model.n_estimators * n_classes
            
            max_depth = self.model.get_params().get('max_depth', 6)
            self.max_leaves = 2 ** max_depth
            
            print(f"   📊 XGBoost multiclass: {self.model.n_estimators} estimators × {n_classes} classes = {self.n_trees} total trees")
        else:
            raise ValueError(f"Unknown model type: {type(self.model)}")

        print(f"   📊 Model type: {self.model_type} | Trees: {self.n_trees} | Max leaves: {self.max_leaves}")

        # Learnable embeddings for each leaf of each tree
        embed_dim = tab_cfg.get('embed_dim', 64)
        self.leaf_embeddings = nn.Embedding(self.n_trees * self.max_leaves, embed_dim)

        # Register tree offsets as buffer
        tree_offsets = torch.arange(self.n_trees) * self.max_leaves
        self.register_buffer('tree_offsets', tree_offsets)

        # Self-attention aggregation
        num_heads = tab_cfg.get('num_heads', 4)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

        self.output_dim = embed_dim
        nn.init.normal_(self.leaf_embeddings.weight, std=0.02)

    def get_leaf_indices(self, X_df) -> np.ndarray:
        """
        ✅ SỬA: Get leaf indices - works for both CatBoost and XGBoost.
        """
        X_transformed = self.pipeline[:-1].transform(X_df)
        
        if self.model_type == 'catboost':
            # CatBoost
            return self.model.calc_leaf_indexes(X_transformed)
        elif self.model_type == 'xgboost':
            # XGBoost: apply() trả về leaf indices
            leaf_indices = self.model.apply(X_transformed)  # [N, n_trees]
            return leaf_indices.astype(np.int64)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def forward(self, leaf_indices: torch.Tensor) -> torch.Tensor:
        """
        ✅ FIXED: Safe forward với bounds checking
        Args:
            leaf_indices: [B, n_trees] - precomputed leaf indices from dataset
        Returns:
            embeddings: [B, embed_dim]
        """
        device = leaf_indices.device
        batch_size = leaf_indices.size(0)
        
        # ✅ SỬA 1: Clip leaf indices (0 đến max_leaves-1)
        leaf_indices = torch.clamp(leaf_indices.long(), 0, self.max_leaves - 1)
        
        # Add offsets to get unique embedding index per tree
        indices = leaf_indices + self.tree_offsets.to(device)  # [B, n_trees]
        
        # ✅ SỬA 2: Clip final indices để chắc chắn trong bounds
        max_valid_index = self.leaf_embeddings.num_embeddings - 1
        indices = torch.clamp(indices, 0, max_valid_index)
        
        # Lookup leaf embeddings
        tree_embs = self.leaf_embeddings(indices)  # [B, n_trees, embed_dim]

        # Prepend CLS token
        cls = self.cls_token.expand(batch_size, -1, -1).to(device)
        seq = torch.cat([cls, tree_embs], dim=1)  # [B, n_trees+1, embed_dim]

        # Self-attention + residual
        attn_out, _ = self.self_attn(seq, seq, seq)
        out = self.norm(seq + attn_out)

        return out[:, 0, :]  # [B, embed_dim] - CLS token