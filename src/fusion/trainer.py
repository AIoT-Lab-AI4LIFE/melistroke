import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import os
import pandas as pd
import numpy as np
from sklearn.metrics import (
    roc_auc_score, f1_score, confusion_matrix, 
    accuracy_score, precision_score, recall_score
)

class FusionTrainer:
    def __init__(self, model, train_loader, val_loader, config, fold_id, exp_manager, logger):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.fold_id = fold_id
        self.exp_manager = exp_manager
        self.logger = logger
        
        self.params = config['training']
        
        # Optimizer (chỉ update tham số yêu cầu grad - tức là phần head)
        self.optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()), 
            lr=float(self.params['learning_rate'])
        )
        self.criterion = nn.CrossEntropyLoss()
        
        self.best_auc = 0.0
        self.history = []

    def train(self):
        for epoch in range(self.params['epochs']):
            # --- TRAIN ---
            self.model.train()
            train_loss_sum = 0
            
            pbar = tqdm(self.train_loader, desc=f"Fold {self.fold_id} Ep {epoch}", leave=False)
            for batch in pbar:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                self.optimizer.zero_grad()
                
                logits = self.model(batch)          # [B, 3]
                loss = self.criterion(logits, batch['label'])  # label: [B] với giá trị 0/1/2
                
                loss.backward()
                self.optimizer.step()
                
                train_loss_sum += loss.item()
                pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
            # Tính trung bình train loss
            avg_train_loss = train_loss_sum / len(self.train_loader)
            
            # --- VALIDATE ---
            metrics, val_loss = self.evaluate()
            
            # --- LOGGING CHI TIẾT ---
            # Format log string đầy đủ hơn
            log_msg = (
                f"[Fold {self.fold_id}][Ep {epoch:02d}] "
                f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"AUC: {metrics['AUC']:.4f} | F1: {metrics['F1']:.4f} | "
                f"Acc: {metrics['Accuracy']:.4f} | "
                f"Precision: {metrics['Precision']:.4f} | Recall: {metrics['Recall']:.4f}"
            )
            self.logger.info(log_msg)
            
            # Lưu history (bao gồm cả Precision/Recall)
            self.history.append({
                'epoch': epoch,
                'train_loss': avg_train_loss,
                'val_loss': val_loss,
                **metrics
            })
            
            # --- CHECKPOINT ---
            if metrics['AUC'] > self.best_auc:
                self.best_auc = metrics['AUC']
                self._save_checkpoint(metrics)
        
        # Save History to CSV
        hist_df = pd.DataFrame(self.history)

        cols = ['epoch', 'train_loss', 'val_loss', 'AUC', 'F1', 'Accuracy', 'Precision', 'Recall']
        existing_cols = [c for c in cols if c in hist_df.columns]
        hist_df = hist_df[existing_cols]

        hist_path = os.path.join(self.exp_manager.log_dir, f"history_fold_{self.fold_id}.csv")
        hist_df.to_csv(hist_path, index=False)
        
        return self.best_auc

    def evaluate(self):
        """
        ✅ SỬA: Evaluate cho MULTICLASS (3 classes).
        """
        self.model.eval()
        all_probs, all_preds, all_labels = [], [], []
        total_loss = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                logits = self.model(batch)  # [B, 3]
                loss = self.criterion(logits, batch['label'])
                total_loss += loss.item()
                
                # ✅ SỬA: MULTICLASS probabilities
                probs = torch.softmax(logits, dim=1)  # [B, 3]
                preds = torch.argmax(probs, dim=1)    # [B]
                
                all_probs.append(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch['label'].cpu().numpy())
        
        # ✅ SỬA: Concatenate probabilities
        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_prob = np.vstack(all_probs)  # [N, 3]
        
        # ✅ SỬA: MULTICLASS metrics
        metrics = {
            'AUC': roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro'),
            'F1': f1_score(y_true, y_pred, average='macro'),
            'Accuracy': accuracy_score(y_true, y_pred),
            'Precision': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'Recall': recall_score(y_true, y_pred, average='macro', zero_division=0)
        }
        
        # ✅ SỬA: Confusion matrix cho 3 classes
        cm = confusion_matrix(y_true, y_pred)
        # Log confusion matrix
        self.logger.info(f"Confusion Matrix:\n{cm}")
        
        # Optional: Per-class metrics
        for i in range(3):
            f1_class = f1_score(y_true, y_pred, labels=[i], average='macro')
            metrics[f'F1_class_{i}'] = f1_class
        
        return metrics, total_loss / len(self.val_loader)

    def _save_checkpoint(self, metrics):
        path = self.exp_manager.get_checkpoint_path(f"fold_{self.fold_id}_best.pth")
        torch.save({
            'model': self.model.state_dict(),
            'metrics': metrics,
            'config': self.config
        }, path)