"""
CARER Loss Functions (Section 3.4, Eq. 1)

  L_align = (1/b²) ‖Q_E − Q_R‖²_F
    where Q_E = Z_E Z_E^T / ‖Z_E‖,  Q_R = Z_R Z_R^T / ‖Z_R‖

  L = L_cls + γ · L_align
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossViewAlignmentLoss(nn.Module):
    def forward(self, z_e: torch.Tensor, z_r: torch.Tensor) -> torch.Tensor:
        b = z_e.size(0)
        z_e = F.normalize(z_e, dim=-1)
        z_r = F.normalize(z_r, dim=-1)
        q_e = z_e @ z_e.t()
        q_r = z_r @ z_r.t()
        return torch.sum((q_e - q_r) ** 2) / (b * b)


class CARERLoss(nn.Module):
    def __init__(self, gamma: float = 0.1, pos_weight: float | None = None):
        super().__init__()
        self.gamma = gamma
        self.align = CrossViewAlignmentLoss()
        if pos_weight is not None and float(pos_weight) > 0:
            self.cls = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor(float(pos_weight), dtype=torch.float32)
            )
        else:
            self.cls = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets, z_e, z_r):
        l_cls = self.cls(logits, targets.float())
        l_align = self.align(z_e, z_r)
        return {"total": l_cls + self.gamma * l_align,
                "cls": l_cls, "align": l_align}
