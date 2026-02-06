import torch
import torch.nn as nn
import torch.nn.functional as F

class DownstreamLoss(nn.Module):
    """
    Hàm Loss cho bài toán phân loại (Downstream).
    Hỗ trợ class weighting (alpha) hoặc Focal Loss.
    """
    def __init__(self, type='ce', weight=None, gamma=2.0):
        super().__init__()
        self.type = type
        self.weight = weight
        self.gamma = gamma
        
        if type == 'bce':
            # BCEWithLogitsLoss tích hợp Sigmoid, ổn định số học
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
        elif type == 'ce':
            self.criterion = nn.CrossEntropyLoss(weight=weight)
    
    def forward(self, logits, targets):
        if self.type == 'bce':
            # BCE yêu cầu targets cùng shape và kiểu float
            return self.criterion(logits.squeeze(), targets.float())
        else:
            return self.criterion(logits, targets.long())

class PretrainLoss(nn.Module):
    """
    Hàm Loss phức hợp cho giai đoạn Pretraining (Reconstruction + Mask Prediction).
    Refactor từ hàm loss() trong class Pretrain cũ.
    """
    def __init__(self, cat_cardinalities, emphasis=0.75, task_weights=[1.5, 0.5]):
        super().__init__()
        self.cat_cardinalities = cat_cardinalities
        self.emphasis = emphasis
        
        # Normalize task weights
        self.task_weights = torch.tensor(task_weights) / sum(task_weights)
        
        self.mse_loss = nn.MSELoss(reduction='none')
        self.cat_ce_loss = nn.CrossEntropyLoss(reduction='none')
        self.mask_bce_loss = nn.BCEWithLogitsLoss()
        self.mask_loss_weight = 2.0

    def forward(self, x_num, x_cat, reconstruct_feature, mask, predict_mask):
        device = x_num.device
        self.task_weights = self.task_weights.to(device)

        # 1. Tách phần Numerical và Categorical từ output tái tạo
        len_num = x_num.size(-1)
        len_cat = reconstruct_feature.size(-1) - len_num
        
        reconstruct_x_num, reconstruct_x_cat = torch.split(reconstruct_feature, [len_num, len_cat], dim=-1)
        
        # 2. Tính trọng số cho Loss dựa trên mask (nhấn mạnh vào phần bị mask hay không)
        w_nums, w_cats = torch.split(
            mask * self.emphasis + (1 - mask) * (1 - self.emphasis), 
            [x_num.size(-1), x_cat.size(-1)], 
            dim=-1
        )

        # 3. Numerical Loss (MSE)
        num_loss = self.task_weights[0] * torch.mul(w_nums, self.mse_loss(x_num, reconstruct_x_num))

        # 4. Categorical Loss (Cross Entropy cho từng cột category)
        # Cần chia output reconstruction thành từng cục tương ứng với vocab size của từng feature
        reconstruct_x_cat_splits = torch.split(reconstruct_x_cat, self.cat_cardinalities, dim=-1)
        cat_targets = torch.unbind(x_cat, dim=-1)
        
        cat_losses = []
        for pred, target in zip(reconstruct_x_cat_splits, cat_targets):
            cat_losses.append(self.cat_ce_loss(pred, target))
            
        total_cat_loss = torch.stack(cat_losses, dim=1)
        cat_loss = self.task_weights[1] * torch.mul(w_cats, total_cat_loss)

        reconstruction_loss = num_loss.mean() + cat_loss.mean()

        # 5. Mask Prediction Loss
        mask_loss = self.mask_loss_weight * self.mask_bce_loss(predict_mask, mask)

        return reconstruction_loss + mask_loss