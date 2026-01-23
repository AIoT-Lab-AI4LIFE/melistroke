import torch
import torch.nn as nn

class FusionClassifier(nn.Module):
    def __init__(self, tab_backbone, text_backbone, config):
        super().__init__()
        self.tab = tab_backbone
        self.text = text_backbone
        
        dim_tab = config['backbones']['tabular']['input_dim']
        dim_text = config['backbones']['text']['input_dim']
        dim_fusion = config['fusion']['dim']
        dropout = config['fusion']['dropout']
        
        # Simple Concatenation Head
        self.head = nn.Sequential(
            nn.Linear(dim_tab + dim_text, dim_fusion),
            nn.BatchNorm1d(dim_fusion),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_fusion, 1)
        )
            
    def forward(self, batch):
        v_tab = self.tab(batch['tab_cont'], batch['tab_cat'])
        v_text = self.text(batch['text_input_ids'], batch['text_attention_mask'])
        
        combined = torch.cat([v_tab, v_text], dim=1)
        return self.head(combined)