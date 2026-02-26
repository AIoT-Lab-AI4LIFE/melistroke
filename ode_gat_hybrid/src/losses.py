import torch
import torch.nn as nn
import torch.nn.functional as F

class CompositeLoss(nn.Module):
    """
    Thực thi Phương trình (11): L = L_CE + lambda_1 * L_temp + lambda_2 * L_reg
    """
    def __init__(self, lambda_1=0.1, lambda_2=0.01):
        super(CompositeLoss, self).__init__()
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, logits, labels, h_ode, attention_weights, mask):
        """
        logits: (Batch, Seq_Len)
        labels: (Batch) - Nhãn cuối cùng của bệnh nhân
        mask: (Batch, Seq_Len) - Bỏ qua các padding step
        """
        B, T = logits.shape
        
        labels_expanded = labels.unsqueeze(1).repeat(1, T) # (B, T)
        ce_loss_matrix = self.bce(logits, labels_expanded.float())
        ce_loss = (ce_loss_matrix * mask).sum() / mask.sum()
        
        if T > 1:
            h_diff = h_ode[:, 1:, :] - h_ode[:, :-1, :] # (B, T-1, ode_dim)
            temp_loss_matrix = (h_diff ** 2).sum(dim=-1) # (B, T-1)
            mask_diff = mask[:, 1:] * mask[:, :-1]
            temp_loss = (temp_loss_matrix * mask_diff).sum() / (mask_diff.sum() + 1e-8)
        else:
            temp_loss = torch.tensor(0.0, device=logits.device)
            
        # Treat attention weights as learned adjacency; penalize dense graphs
        reg_loss_matrix = (attention_weights ** 2).sum(dim=(2, 3)) # (B, T)
        reg_loss = (reg_loss_matrix * mask).sum() / mask.sum()
        
        total_loss = ce_loss + (self.lambda_1 * temp_loss) + (self.lambda_2 * reg_loss)
        
        return total_loss, ce_loss, temp_loss, reg_loss
