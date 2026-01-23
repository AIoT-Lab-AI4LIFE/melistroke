"""
Training Pipeline for Stroke Classification
Includes comprehensive metrics, early stopping, and checkpointing
"""
import logging
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import os
import numpy as np
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, 
    recall_score, confusion_matrix, classification_report
)
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class NoteTrainer:
    def __init__(
        self, 
        model: nn.Module,
        train_loader,
        val_loader,
        exp_config: Dict,
        global_config: Dict,
        fold_id: int
    ):
        """
        Initialize trainer
        
        Args:
            model: PyTorch model
            train_loader: Training data loader
            val_loader: Validation data loader
            exp_config: Experiment-specific config
            global_config: Global configuration
            fold_id: Current fold number
        """
        self.exp_cfg = exp_config
        self.global_cfg = global_config
        self.fold_id = fold_id
        
        # Device setup
        self.device = self._setup_device()
        self.model = model.to(self.device)
        
        # Data loaders
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Output directory
        self.save_dir = os.path.join(
            global_config['output']['root_dir'],
            global_config['current_experiment'],
            'models'
        )
        os.makedirs(self.save_dir, exist_ok=True)
        
        # Loss function with class weights
        self.criterion = self._setup_loss()
        
        # Optimizer and scheduler
        self.optimizer = self._setup_optimizer()
        self.scheduler = self._setup_scheduler()
        
        # Early stopping
        self.patience = global_config['training']['early_stopping_patience']
        self.best_val_loss = float('inf')
        self.best_val_auc = 0.0
        self.patience_counter = 0
        
        self.logger = logging.getLogger(f"Fold_{fold_id}")

        # Enhanced history tracking
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_auc': [],
            'val_f1': [],
            'val_precision': [],
            'val_recall': [],
            'learning_rates': []
        }

        # Checkpoint resume support
        self.start_epoch = 0
        self.resume_checkpoint = None
    
    def _setup_device(self) -> torch.device:
        """Setup computing device"""
        device_config = self.global_cfg.get('device', {})
        
        if device_config.get('cuda', True) and torch.cuda.is_available():
            cuda_device = device_config.get('cuda_device', 0)
            if cuda_device == -1:
                device = torch.device('cuda')
            else:
                device = torch.device(f'cuda:{cuda_device}')
            print(f"   🖥️  Using device: {device} ({torch.cuda.get_device_name(device)})")
        else:
            device = torch.device('cpu')
            print(f"   🖥️  Using device: CPU")
        
        return device
    
    def _setup_loss(self) -> nn.Module:
        """Setup loss function with optional class weights"""
        class_weights = self.global_cfg['data'].get('class_weights')
        
        if class_weights is not None:
            weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
            print(f"   ⚖️  Using class weights: {class_weights}")
        else:
            weights = None
            print(f"   ⚖️  No class weights (balanced loss)")
        
        return nn.CrossEntropyLoss(weight=weights)
    
    def _setup_optimizer(self) -> AdamW:
        """Setup AdamW optimizer"""
        return AdamW(
            self.model.parameters(),
            lr=float(self.exp_cfg['learning_rate']),
            weight_decay=self.exp_cfg.get('weight_decay', 0.01)
        )
    
    def _setup_scheduler(self):
        """Setup learning rate scheduler with warmup"""
        total_steps = len(self.train_loader) * self.exp_cfg['epochs']
        warmup_steps = self.exp_cfg.get('warmup_steps', 0)
        
        return get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
    
    def train(self):
        """Main training loop with detailed logging"""
        self.logger.info("="*70)
        self.logger.info(f"Starting training for Fold {self.fold_id}")
        self.logger.info(f"Train samples: {len(self.train_loader.dataset)}")
        self.logger.info(f"Val samples: {len(self.val_loader.dataset)}")
        self.logger.info(f"Model: {self.model.checkpoint_name}")
        self.logger.info(f"Learning rate: {self.exp_cfg['learning_rate']}")
        self.logger.info(f"Batch size: {self.exp_cfg['batch_size']}")
        self.logger.info(f"Epochs: {self.exp_cfg['epochs']}")
        self.logger.info("="*70)
        
        for epoch in range(self.start_epoch, self.exp_cfg['epochs']):
            # Training phase
            train_loss = self._train_epoch(epoch)
            
            # Validation phase
            val_loss, val_metrics = self.evaluate(self.val_loader)
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_auc'].append(val_metrics['AUC'])
            self.history['val_f1'].append(val_metrics['F1'])
            self.history['val_precision'].append(val_metrics['Precision'])
            self.history['val_recall'].append(val_metrics['Recall'])
            self.history['learning_rates'].append(current_lr)
            
            # Log epoch results
            self.logger.info(
                f"Epoch {epoch+1:02d}/{self.exp_cfg['epochs']:02d} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"AUC: {val_metrics['AUC']:.4f} | F1: {val_metrics['F1']:.4f} | "
                f"LR: {current_lr:.2e}"
            )
            
            # Print to console (keep existing format)
            print(
                f"      Epoch {epoch+1:02d}/{self.exp_cfg['epochs']:02d} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"AUC: {val_metrics['AUC']:.4f} | F1: {val_metrics['F1']:.4f}"
            )
            
            # Checkpointing and early stopping
            if self._should_save_checkpoint(val_loss, val_metrics['AUC']):
                self.best_val_loss = val_loss
                self.best_val_auc = val_metrics['AUC']
                self._save_checkpoint(epoch, val_metrics)
                self.patience_counter = 0
                self.logger.info(f"✓ New best model saved (AUC: {val_metrics['AUC']:.4f})")
            else:
                self.patience_counter += 1
                self.logger.info(f"Patience: {self.patience_counter}/{self.patience}")
                
            # Save history after each epoch
            self._save_history()
                
            if self.patience_counter >= self.patience:
                self.logger.info(f"Early stopping triggered at epoch {epoch+1}")
                print(f"      🛑 Early stopping triggered at epoch {epoch+1}")
                break
        
        self.logger.info(f"Training completed for Fold {self.fold_id}")
        self.logger.info(f"Best Val Loss: {self.best_val_loss:.4f}")
        self.logger.info(f"Best Val AUC: {self.best_val_auc:.4f}")
    
    def _train_epoch(self, epoch: int) -> float:
        """Train one epoch"""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(
            self.train_loader, 
            desc=f"      Epoch {epoch+1}", 
            leave=False,
            disable=not self.global_cfg['output'].get('verbose', True)
        )
        
        for batch in pbar:
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(input_ids, attention_mask)
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.exp_cfg.get('gradient_clip'):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.exp_cfg['gradient_clip']
                )
            
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        return total_loss / len(self.train_loader)
    
    def evaluate(self, loader=None) -> Tuple[float, Dict]:
        """
        Evaluate model on validation/test set
        
        Args:
            loader: Data loader (uses val_loader if None)
            
        Returns:
            Tuple of (average_loss, metrics_dict)
        """
        loader = loader if loader is not None else self.val_loader
        self.model.eval()
        
        total_loss = 0
        all_preds = []
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                logits = self.model(input_ids, attention_mask)
                loss = self.criterion(logits, labels)
                total_loss += loss.item()
                
                # Get predictions and probabilities
                probs = torch.softmax(logits, dim=1)[:, 1]
                preds = (probs >= 0.5).long()
                
                all_probs.extend(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate comprehensive metrics
        metrics = self._calculate_metrics(all_labels, all_preds, all_probs)
        avg_loss = total_loss / len(loader)
        
        return avg_loss, metrics
    
    def _calculate_metrics(self, labels, preds, probs) -> Dict:
        """Calculate comprehensive classification metrics"""
        labels = np.array(labels)
        preds = np.array(preds)
        probs = np.array(probs)
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
        
        metrics = {
            'AUC': roc_auc_score(labels, probs),
            'F1': f1_score(labels, preds),
            'Precision': precision_score(labels, preds, zero_division=0),
            'Recall': recall_score(labels, preds, zero_division=0),
            'Specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'TP': int(tp),
            'TN': int(tn),
            'FP': int(fp),
            'FN': int(fn)
        }
        
        return metrics
    
    def _should_save_checkpoint(self, val_loss: float, val_auc: float) -> bool:
        """Determine if current model should be saved"""
        metric_name = self.global_cfg['training'].get('metric_for_best_model', 'val_loss')
        
        if metric_name == 'val_loss':
            return val_loss < self.best_val_loss
        elif metric_name == 'auc':
            return val_auc > self.best_val_auc
        else:
            return val_loss < self.best_val_loss
    
    def _save_checkpoint(self, epoch: int, metrics: Dict = None):
        """Save comprehensive model checkpoint"""
        checkpoint_path = os.path.join(
            self.save_dir, 
            f"best_fold_{self.fold_id}.pth"
        )
        
        # Also save epoch-specific checkpoint for resume
        epoch_checkpoint_path = os.path.join(
            self.save_dir,
            f"fold_{self.fold_id}_epoch_{epoch+1}.pth"
        )
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_auc': self.best_val_auc,
            'history': self.history,
            'config': self.exp_cfg,
            'fold_id': self.fold_id,
        }
        
        if metrics:
            checkpoint['val_metrics'] = metrics
        
        # Save best checkpoint
        torch.save(checkpoint, checkpoint_path)
        
        # Save epoch checkpoint (can be used for resume)
        torch.save(checkpoint, epoch_checkpoint_path)
        
        self.logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        # Keep only last 2 epoch checkpoints to save space
        self._cleanup_old_checkpoints(epoch)

    def _cleanup_old_checkpoints(self, current_epoch: int, keep_last: int = 2):
        """Remove old epoch checkpoints to save disk space"""
        if current_epoch < keep_last:
            return
        
        old_epoch = current_epoch - keep_last
        old_checkpoint = os.path.join(
            self.save_dir,
            f"fold_{self.fold_id}_epoch_{old_epoch}.pth"
        )
        
        if os.path.exists(old_checkpoint):
            os.remove(old_checkpoint)
    
    def _save_history(self):
        """Save training history to JSON and CSV"""
        import json
        
        # Save as JSON
        history_path = os.path.join(
            self.save_dir.replace('models', 'logs'),
            f"history_fold_{self.fold_id}.json"
        )
        os.makedirs(os.path.dirname(history_path), exist_ok=True)
        
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        # Save as CSV for easy plotting
        history_df = pd.DataFrame(self.history)
        history_df['epoch'] = range(1, len(history_df) + 1)
        csv_path = history_path.replace('.json', '.csv')
        history_df.to_csv(csv_path, index=False)
        
        self.logger.info(f"Training history saved to {csv_path}")

    def load_best_checkpoint(self):
        """Load best model checkpoint"""
        checkpoint_path = os.path.join(
            self.save_dir, 
            f"best_fold_{self.fold_id}.pth"
        )
        
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"   ✅ Loaded best checkpoint from epoch {checkpoint['epoch']+1}")
        else:
            print(f"   ⚠️  No checkpoint found at {checkpoint_path}")

    def resume_from_checkpoint(self, checkpoint_path: str):
        """
        Resume training from checkpoint
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        if not os.path.exists(checkpoint_path):
            self.logger.warning(f"Checkpoint not found: {checkpoint_path}")
            return False
        
        self.logger.info(f"Resuming from checkpoint: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        # Restore model, optimizer, scheduler states
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # Restore training state
        self.start_epoch = checkpoint['epoch'] + 1
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_val_auc = checkpoint.get('best_val_auc', 0.0)
        self.history = checkpoint.get('history', self.history)
        
        self.logger.info(f"Resumed from epoch {self.start_epoch}")
        self.logger.info(f"Best val loss so far: {self.best_val_loss:.4f}")
        
        return True