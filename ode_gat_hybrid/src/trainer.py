import torch
from tqdm import tqdm
import numpy as np
from src.metrics import calculate_metrics

class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, scheduler, device, config):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.clip_val = config['training']['gradient_clip_val']
        self.epochs = config['training']['epochs']

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        all_preds, all_labels = [], []
        
        pbar = tqdm(self.train_loader, desc="Training")
        for features, times, mask, labels in pbar:
            features, times, mask, labels = features.to(self.device), times.to(self.device), mask.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            logits, h_ode, att_weights = self.model(features, times, mask, self.model.adj_matrix)
            
            loss, ce_loss, temp_loss, reg_loss = self.criterion(logits, labels, h_ode, att_weights, mask)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_val)
            self.optimizer.step()
            
            total_loss += loss.item()
            
            seq_lengths = mask.sum(dim=1).long() - 1
            last_logits = logits[torch.arange(len(logits)), seq_lengths]
            probs = torch.sigmoid(last_logits).detach().cpu().numpy()
            
            all_preds.extend(probs)
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'Loss': loss.item(), 'CE': ce_loss.item()})
            
        self.scheduler.step()
        metrics = calculate_metrics(all_labels, all_preds)
        return total_loss / len(self.train_loader), metrics

    def evaluate(self):
        self.model.eval()
        total_loss = 0
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for features, times, mask, labels in self.val_loader:
                features, times, mask, labels = features.to(self.device), times.to(self.device), mask.to(self.device), labels.to(self.device)
                
                logits, h_ode, att_weights = self.model(features, times, mask, self.model.adj_matrix)
                loss, _, _, _ = self.criterion(logits, labels, h_ode, att_weights, mask)
                total_loss += loss.item()
                
                seq_lengths = mask.sum(dim=1).long() - 1
                last_logits = logits[torch.arange(len(logits)), seq_lengths]
                probs = torch.sigmoid(last_logits).cpu().numpy()
                
                all_preds.extend(probs)
                all_labels.extend(labels.cpu().numpy())
                
        metrics = calculate_metrics(all_labels, all_preds)
        return total_loss / len(self.val_loader), metrics

    def fit(self):
        best_auc = 0
        for epoch in range(1, self.epochs + 1):
            print(f"\nEpoch {epoch}/{self.epochs}")
            train_loss, train_metrics = self.train_epoch()
            val_loss, val_metrics = self.evaluate()
            
            print(f"Train Loss: {train_loss:.4f} | AUC: {train_metrics['AUC']:.4f} | F1: {train_metrics['F1']:.4f}")
            print(f"Val Loss:   {val_loss:.4f} | AUC: {val_metrics['AUC']:.4f} | Brier: {val_metrics['Brier']:.4f}")
            
            if val_metrics['AUC'] > best_auc:
                best_auc = val_metrics['AUC']
                torch.save(self.model.state_dict(), 'best_hybrid_model.pth')
                print(" -> [Saved Best Model]")