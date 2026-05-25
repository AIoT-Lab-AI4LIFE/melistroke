import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_weight_tensor(class_weights):
    if class_weights is None:
        return None
    if not torch.is_tensor(class_weights):
        class_weights = torch.tensor(class_weights, dtype=torch.float32)
    return class_weights.float()


def multiclass_classification_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights=None,
    loss_name: str = "cross_entropy",
    focal_gamma: float = 2.0,
    reduction: str = "mean",
) -> torch.Tensor:
    loss_name = str(loss_name).lower()
    if loss_name not in {"cross_entropy", "focal"}:
        raise ValueError(f"Unsupported classification loss: {loss_name}")

    weights = _to_weight_tensor(class_weights)
    if weights is not None and weights.device != logits.device:
        weights = weights.to(logits.device)

    log_probs = F.log_softmax(logits, dim=1)
    ce_loss = F.nll_loss(log_probs, labels, weight=weights, reduction="none")

    if loss_name == "focal":
        log_pt = log_probs.gather(dim=1, index=labels.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp().clamp(min=1e-8, max=1.0)
        ce_loss = ((1.0 - pt) ** float(focal_gamma)) * ce_loss

    if reduction == "none":
        return ce_loss
    if reduction == "sum":
        return ce_loss.sum()
    if reduction == "mean":
        return ce_loss.mean()
    raise ValueError(f"Unsupported reduction: {reduction}")


class WeightedFocalLoss(nn.Module):
    def __init__(self, class_weights=None, gamma: float = 2.0):
        super().__init__()
        weights = _to_weight_tensor(class_weights)
        if weights is None:
            weights = torch.tensor([], dtype=torch.float32)
        self.register_buffer("class_weights", weights, persistent=False)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        weights = self.class_weights if self.class_weights.numel() > 0 else None
        return multiclass_classification_loss(
            logits=logits,
            labels=labels,
            class_weights=weights,
            loss_name="focal",
            focal_gamma=self.gamma,
            reduction="mean",
        )


def build_classification_criterion(
    loss_name: str = "cross_entropy",
    class_weights=None,
    focal_gamma: float = 2.0,
) -> nn.Module:
    loss_name = str(loss_name).lower()
    weights = _to_weight_tensor(class_weights)
    if loss_name == "cross_entropy":
        return nn.CrossEntropyLoss(weight=weights)
    if loss_name == "focal":
        return WeightedFocalLoss(class_weights=weights, gamma=focal_gamma)
    raise ValueError(f"Unsupported classification loss: {loss_name}")


class ODEGATCompositeLoss(nn.Module):
    """
    L = L_CE + lambda_1 * L_temp + lambda_2 * L_reg
    - L_CE: classification loss over time steps (masked)
    - L_temp: smoothness of ODE hidden states
    - L_reg: sparsity regularization on attention weights
    """
    requires_aux = True

    def __init__(
        self,
        lambda_1=0.1,
        lambda_2=0.01,
        class_weights=None,
        ce_mode="last",
        classification_loss="cross_entropy",
        focal_gamma=2.0,
    ):
        super().__init__()
        weights = _to_weight_tensor(class_weights)
        if weights is None:
            weights = torch.tensor([], dtype=torch.float32)
        self.register_buffer("class_weights", weights, persistent=False)
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.ce_mode = ce_mode
        self.classification_loss = str(classification_loss).lower()
        self.focal_gamma = float(focal_gamma)

    def forward(self, logits, labels, h_ode, attention_weights, mask):
        """
        logits: (B, T, C)
        labels: (B,)
        h_ode: (B, T, H)
        attention_weights: (B, T, N, N)
        mask: (B, T)
        """
        weights = self.class_weights if self.class_weights.numel() > 0 else None
        if logits.dim() == 2:
            ce_loss = multiclass_classification_loss(
                logits=logits,
                labels=labels,
                class_weights=weights,
                loss_name=self.classification_loss,
                focal_gamma=self.focal_gamma,
                reduction="mean",
            )
            T = 1
        else:
            B, T, C = logits.shape
            if self.ce_mode == "all":
                labels_expanded = labels.unsqueeze(1).repeat(1, T)
                logits_flat = logits.view(B * T, C)
                labels_flat = labels_expanded.reshape(B * T)
                ce_flat = multiclass_classification_loss(
                    logits=logits_flat,
                    labels=labels_flat,
                    class_weights=weights,
                    loss_name=self.classification_loss,
                    focal_gamma=self.focal_gamma,
                    reduction="none",
                )
                mask_flat = mask.reshape(B * T)
                ce_loss = (ce_flat * mask_flat).sum() / (mask_flat.sum() + 1e-8)
            else:
                last_idx = (mask.sum(dim=1).long() - 1).clamp(min=0)
                last_logits = logits[torch.arange(B, device=logits.device), last_idx]
                ce_loss = multiclass_classification_loss(
                    logits=last_logits,
                    labels=labels,
                    class_weights=weights,
                    loss_name=self.classification_loss,
                    focal_gamma=self.focal_gamma,
                    reduction="mean",
                )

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
