import torch
import torch.nn as nn
import joblib
import os
from src.strokeformer_core.model import FITransformer
from src.text.model_factory import TextModelFactory

class BackboneFactory:
    @staticmethod
    def get_tabular(config, fold_id):
        # Load logic cho StrokeFormer
        type_name = config['backbones']['tabular']['type']
        if type_name == "StrokeFormer":
            return StrokeFormerBackbone(config, fold_id)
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
        # Truy cập vào wrapper gốc
        wrapper = pipeline.named_steps['clf']
        
        # Khởi tạo lại model FITransformer dựa trên config đã lưu trong wrapper
        self.model = FITransformer(
            n_num_features=wrapper.num_cont,
            cat_cardinalities=wrapper.categories_,
            d_token=wrapper.dim,
            n_blocks=wrapper.depth,
            n_heads=wrapper.heads,
            attention_dropout=wrapper.attn_dropout,
            # === SỬA LỖI TẠI ĐÂY (ffn_dropout -> ff_dropout) ===
            ffn_dropout=wrapper.ff_dropout 
            # ====================================================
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
            for p in self.model.parameters(): p.requires_grad = False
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
            for p in self.model.parameters(): p.requires_grad = False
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
            for p in self.model.parameters(): p.requires_grad = False
            self.model.eval()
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
            for p in self.model.parameters(): p.requires_grad = False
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
            for p in self.model.parameters(): p.requires_grad = False
            self.model.eval()
        self.output_dim = getattr(self.model.config, 'hidden_size', text_cfg.get('input_dim', 768))

    def forward(self, input_ids, attention_mask):
        outputs = self.model.backbone(input_ids, attention_mask)
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            return outputs.pooler_output
        return outputs.last_hidden_state[:, 0, :]
