import torch
import torch.nn as nn


class ODEGATCompositeLoss(nn.Module):
    """
    L = L_CE + lambda_1 * L_temp + lambda_2 * L_reg
    - L_CE: cross-entropy over time steps (masked)
    - L_temp: smoothness of ODE hidden states
    - L_reg: sparsity regularization on attention weights
    """
    requires_aux = True

    def __init__(self, lambda_1=0.1, lambda_2=0.01, class_weights=None, ce_mode="last"):
        super().__init__()
        if class_weights is not None and not torch.is_tensor(class_weights):
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.class_weights = class_weights
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.ce_mode = ce_mode
        self.ce = nn.CrossEntropyLoss(weight=class_weights, reduction="none")

    def forward(self, logits, labels, h_ode, attention_weights, mask):
        """
        logits: (B, T, C)
        labels: (B,)
        h_ode: (B, T, H)
        attention_weights: (B, T, N, N)
        mask: (B, T)
        """
        if logits.dim() == 2:
            ce_loss = self.ce(logits, labels).mean()
            B = logits.size(0)
            T = 1
        else:
            B, T, C = logits.shape
            if self.ce_mode == "all":
                labels_expanded = labels.unsqueeze(1).repeat(1, T)
                logits_flat = logits.view(B * T, C)
                labels_flat = labels_expanded.reshape(B * T)
                ce_flat = self.ce(logits_flat, labels_flat)
                mask_flat = mask.reshape(B * T)
                ce_loss = (ce_flat * mask_flat).sum() / (mask_flat.sum() + 1e-8)
            else:
                last_idx = (mask.sum(dim=1).long() - 1).clamp(min=0)
                last_logits = logits[torch.arange(B, device=logits.device), last_idx]
                ce_loss = self.ce(last_logits, labels).mean()

        if T > 1:
            h_diff = h_ode[:, 1:, :] - h_ode[:, :-1, :]
            temp_loss_matrix = (h_diff ** 2).mean(dim=-1)
            mask_diff = mask[:, 1:] * mask[:, :-1]
            temp_loss = (temp_loss_matrix * mask_diff).sum() / (mask_diff.sum() + 1e-8)
        else:
            temp_loss = torch.tensor(0.0, device=logits.device)

        reg_loss_matrix = (attention_weights ** 2).mean(dim=(2, 3))
        reg_loss = (reg_loss_matrix * mask).sum() / (mask.sum() + 1e-8)

        total = ce_loss + self.lambda_1 * temp_loss + self.lambda_2 * reg_loss
        return total, ce_loss, temp_loss, reg_loss
