import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig, AutoTokenizer
from typing import Dict, Any

class BaseTextClassifier(nn.Module):
    """
    Universal wrapper for Transformer-based binary classification
    Handles different pooling strategies automatically
    """
    def __init__(self, checkpoint: str, dropout_rate: float = 0.1, num_labels: int = 2):
        """
        Args:
            checkpoint: HuggingFace model checkpoint
            dropout_rate: Dropout probability
            num_labels: Number of output classes (default 2 for binary)
        """
        super().__init__()
        
        # Load pretrained config and model
        self.config = AutoConfig.from_pretrained(checkpoint)
        self.backbone = AutoModel.from_pretrained(checkpoint)
        
        # Classification head
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.config.hidden_size, num_labels)
        
        # Store checkpoint for reference
        self.checkpoint_name = checkpoint
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with smart pooling
        
        Args:
            input_ids: Token IDs (batch_size, seq_len)
            attention_mask: Attention mask (batch_size, seq_len)
            
        Returns:
            logits: Class logits (batch_size, num_labels)
        """
        # Get encoder outputs
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Smart pooling strategy
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            # Use pooler if available (standard BERT, RoBERTa)
            pooled_output = outputs.pooler_output
        else:
            # Fallback to [CLS] token (first token)
            # Works for DistilBERT, ModernBERT, etc.
            pooled_output = outputs.last_hidden_state[:, 0, :]
        
        # Classification
        x = self.dropout(pooled_output)
        logits = self.classifier(x)
        
        return logits
    
    def get_num_params(self) -> int:
        """Count total trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LongformerClassifier(BaseTextClassifier):
    """
    Extended classifier for Longformer with global attention support
    """
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward with global attention on [CLS] token
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            
        Returns:
            logits: Class logits
        """
        # Create global attention mask (attend to [CLS] token)
        global_attention_mask = torch.zeros_like(input_ids)
        global_attention_mask[:, 0] = 1  # [CLS] token gets global attention
        
        # Forward pass with global attention
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask
        )
        
        # Use [CLS] token representation
        pooled_output = outputs.last_hidden_state[:, 0, :]
        
        x = self.dropout(pooled_output)
        logits = self.classifier(x)
        
        return logits


class TextModelFactory:
    """
    Factory for creating text classification models and tokenizers
    """
    
    @staticmethod
    def create_model(experiment_config: Dict[str, Any]) -> nn.Module:
        """
        Create model based on experiment configuration
        
        Args:
            experiment_config: Experiment config dict from YAML
            
        Returns:
            Initialized model
        """
        arch_type = experiment_config.get('model_arch', 'bert').lower()
        checkpoint = experiment_config['checkpoint']
        dropout = experiment_config.get('dropout_rate', 0.1)
        
        print(f"   🏭 Creating model: {arch_type} | {checkpoint}")
        
        # Select appropriate model class
        if arch_type == 'longformer':
            model = LongformerClassifier(checkpoint, dropout)
        elif arch_type in ['bert', 'roberta', 'distilbert', 'modernbert']:
            model = BaseTextClassifier(checkpoint, dropout)
        else:
            raise ValueError(f"Unsupported model architecture: {arch_type}")
        
        # Print model info
        num_params = model.get_num_params()
        print(f"   📊 Model initialized with {num_params:,} trainable parameters")
        
        return model
    
    @staticmethod
    def get_tokenizer(experiment_config: Dict[str, Any]) -> AutoTokenizer:
        """
        Get tokenizer for the specified checkpoint
        
        Args:
            experiment_config: Experiment config dict
            
        Returns:
            HuggingFace tokenizer
        """
        checkpoint = experiment_config['checkpoint']
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        
        print(f"   🔤 Loaded tokenizer from: {checkpoint}")
        
        return tokenizer