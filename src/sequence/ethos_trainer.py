import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.sequence.classification_utils import (
    class_labels,
    compute_classification_metrics,
    probability_columns,
    resolve_task_num_classes,
)
from src.sequence.ethos_dataset import ethos_collate
from src.sequence.losses import build_classification_criterion


class EthosSequenceTrainer:
    def __init__(
        self,
        model,
        train_ds,
        val_ds,
        config,
        logger,
        fold_id,
        output_dir,
        label_token_ids,
        model_name="ethos_transformer",
    ):
        self.model = model
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.cfg = config
        self.logger = logger
        self.fold_id = fold_id
        self.model_name = model_name
        self.label_token_ids = list(label_token_ids)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.out_dir = output_dir
        self.model_dir = os.path.join(output_dir, "models")
        self.pred_dir = os.path.join(output_dir, "predictions")
        self.res_dir = os.path.join(output_dir, "results")
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.pred_dir, exist_ok=True)
        os.makedirs(self.res_dir, exist_ok=True)

        train_cfg = config["training"]
        loss_cfg = config.get("loss", {})
        self.batch_size = int(train_cfg["batch_size"])
        self.epochs = int(train_cfg["epochs"])
        self.patience = int(train_cfg["early_stopping_patience"])
        self.grad_clip = float(train_cfg.get("grad_clip", 0.0))
        self.pretrain_epochs = int(train_cfg.get("pretrain_epochs", 0))
        self.pretrain_patience = int(train_cfg.get("pretrain_patience", 0))
        self.classification_loss_name = str(
            loss_cfg.get("classification_loss", train_cfg.get("classification_loss", "cross_entropy"))
        ).lower()
        self.focal_gamma = float(loss_cfg.get("focal_gamma", train_cfg.get("focal_gamma", 2.0)))
        self.stage2_loss_mode = str(loss_cfg.get("stage2_loss_mode", "lm_only")).lower()
        if self.stage2_loss_mode not in {"lm_only", "cls_only", "combined"}:
            raise ValueError(
                f"Unsupported stage2_loss_mode: {self.stage2_loss_mode}. "
                "Choose from {'lm_only', 'cls_only', 'combined'}."
            )
        self.stage2_cls_weight = float(loss_cfg.get("stage2_cls_weight", 1.0))
        self.stage2_lm_weight = float(loss_cfg.get("stage2_lm_weight", 1.0))
        self.num_classes = resolve_task_num_classes(
            config, fallback=int(config["model"].get("num_classes", 3))
        )
        self.class_labels = class_labels(self.num_classes)

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg.get("weight_decay", 1e-5)),
            betas=tuple(train_cfg.get("betas", [0.9, 0.95])),
        )
        self.pretrain_optimizer = AdamW(
            self.model.parameters(),
            lr=float(train_cfg.get("pretrain_learning_rate", train_cfg["learning_rate"])),
            weight_decay=float(
                train_cfg.get("pretrain_weight_decay", train_cfg.get("weight_decay", 1e-5))
            ),
            betas=tuple(train_cfg.get("betas", [0.9, 0.95])),
        )

        class_weights = train_cfg.get("class_weights")
        if class_weights is not None and not torch.is_tensor(class_weights):
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
        self.cls_criterion = build_classification_criterion(
            loss_name=self.classification_loss_name,
            class_weights=class_weights,
            focal_gamma=self.focal_gamma,
        )
        if isinstance(self.cls_criterion, nn.Module):
            self.cls_criterion = self.cls_criterion.to(self.device)

        self.best_auc = -1.0
        self.best_state = None
        self.history = []

    def _get_loader(self, dataset, shuffle=False):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
            collate_fn=ethos_collate,
        )

    def _combine_stage2_losses(self, lm_loss, cls_loss):
        if self.stage2_loss_mode == "lm_only":
            return lm_loss
        if self.stage2_loss_mode == "cls_only":
            return self.stage2_cls_weight * cls_loss
        return self.stage2_cls_weight * cls_loss + self.stage2_lm_weight * lm_loss

    def _forward_train_batch(self, batch):
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        prefix_ids = batch["prefix_ids"].to(self.device)
        prefix_mask = batch["prefix_mask"].to(self.device)
        labels = batch["label"].to(self.device)
        note_seq = batch.get("note_seq")
        if note_seq is not None:
            note_seq = note_seq.to(self.device)
        visit_lengths = batch.get("visit_lengths")
        if visit_lengths is not None:
            visit_lengths = visit_lengths.to(self.device)

        lm_loss, _ = self.model.compute_lm_loss(input_ids, attention_mask)
        try:
            cls_logits = self.model.classify_from_prefix(
                prefix_ids=prefix_ids,
                prefix_mask=prefix_mask,
                label_token_ids=self.label_token_ids,
                note_seq=note_seq,
                visit_lengths=visit_lengths,
            )
        except TypeError:
            cls_logits = self.model.classify_from_prefix(
                prefix_ids=prefix_ids,
                prefix_mask=prefix_mask,
                label_token_ids=self.label_token_ids,
            )
        cls_loss = self.cls_criterion(cls_logits, labels)
        total_loss = self._combine_stage2_losses(lm_loss, cls_loss)
        stats = {
            "lm_loss": float(lm_loss.detach().item()),
            "cls_loss": float(cls_loss.detach().item()),
            "total_loss": float(total_loss.detach().item()),
        }
        return total_loss, stats

    def _forward_pretrain_batch(self, batch):
        prefix_ids = batch["prefix_ids"].to(self.device)
        prefix_mask = batch["prefix_mask"].to(self.device)
        loss, _ = self.model.compute_lm_loss(prefix_ids, prefix_mask)
        return loss

    def _forward_eval_batch(self, batch):
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        prefix_ids = batch["prefix_ids"].to(self.device)
        prefix_mask = batch["prefix_mask"].to(self.device)
        labels = batch["label"].to(self.device)
        note_seq = batch.get("note_seq")
        if note_seq is not None:
            note_seq = note_seq.to(self.device)
        visit_lengths = batch.get("visit_lengths")
        if visit_lengths is not None:
            visit_lengths = visit_lengths.to(self.device)

        lm_loss, _ = self.model.compute_lm_loss(input_ids, attention_mask)
        try:
            cls_logits = self.model.classify_from_prefix(
                prefix_ids=prefix_ids,
                prefix_mask=prefix_mask,
                label_token_ids=self.label_token_ids,
                note_seq=note_seq,
                visit_lengths=visit_lengths,
            )
        except TypeError:
            cls_logits = self.model.classify_from_prefix(
                prefix_ids=prefix_ids,
                prefix_mask=prefix_mask,
                label_token_ids=self.label_token_ids,
            )
        cls_loss = self.cls_criterion(cls_logits, labels)
        total_loss = self._combine_stage2_losses(lm_loss, cls_loss)
        stats = {
            "lm_loss": float(lm_loss.detach().item()),
            "cls_loss": float(cls_loss.detach().item()),
            "total_loss": float(total_loss.detach().item()),
        }
        return cls_logits, total_loss, stats

    def train(self):
        train_loader = self._get_loader(self.train_ds, shuffle=True)
        val_loader = self._get_loader(self.val_ds, shuffle=False)

        self.logger.info(
            f"Fold {self.fold_id} | Train: {len(self.train_ds)} | Val: {len(self.val_ds)}"
        )
        self.logger.info(
            f"ETHOS stage-2 loss mode={self.stage2_loss_mode} | "
            f"classification_loss={self.classification_loss_name} | "
            f"cls_weight={self.stage2_cls_weight} | lm_weight={self.stage2_lm_weight}"
        )

        if self.pretrain_epochs > 0:
            self._pretrain(train_loader, val_loader)

        patience_counter = 0
        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0.0
            total_lm_loss = 0.0
            total_cls_loss = 0.0

            for batch in train_loader:
                self.optimizer.zero_grad()
                loss, batch_stats = self._forward_train_batch(batch)
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
                total_loss += loss.item()
                total_lm_loss += batch_stats["lm_loss"]
                total_cls_loss += batch_stats["cls_loss"]

            train_loss = total_loss / max(len(train_loader), 1)
            train_lm_loss = total_lm_loss / max(len(train_loader), 1)
            train_cls_loss = total_cls_loss / max(len(train_loader), 1)
            metrics, val_total_loss, val_lm_loss, val_cls_loss = self.evaluate(val_loader)

            log_msg = (
                f"[Fold {self.fold_id}][Ep {epoch:02d}] "
                f"Train Loss: {train_loss:.4f} | Train Cls: {train_cls_loss:.4f} | "
                f"Train LM: {train_lm_loss:.4f} | Val Loss: {val_total_loss:.4f} | "
                f"Val Cls: {val_cls_loss:.4f} | Val LM: {val_lm_loss:.4f} | "
                f"AUC: {metrics['AUC']:.4f} | F1: {metrics['F1']:.4f} | "
                f"Acc: {metrics['Accuracy']:.4f} | "
                f"Precision: {metrics['Precision']:.4f} | Recall: {metrics['Recall']:.4f}"
            )
            if self.num_classes == 2 and all(k in metrics for k in ("TP", "FP", "TN", "FN")):
                log_msg += (
                    f" | TP: {metrics['TP']} | FP: {metrics['FP']}"
                    f" | TN: {metrics['TN']} | FN: {metrics['FN']}"
                )
            self.logger.info(log_msg)

            self.history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_lm_loss": train_lm_loss,
                    "train_cls_loss": train_cls_loss,
                    "val_loss": val_total_loss,
                    "val_lm_loss": val_lm_loss,
                    "val_cls_loss": val_cls_loss,
                    **metrics,
                }
            )

            if metrics["AUC"] > self.best_auc:
                self.best_auc = metrics["AUC"]
                self.best_state = {
                    "model": self.model.state_dict(),
                    "metrics": metrics,
                    "epoch": epoch,
                }
                self._save_checkpoint()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    self.logger.info(
                        f"Early stopping at epoch {epoch + 1} (patience={self.patience})"
                    )
                    break

        if self.best_state:
            self.model.load_state_dict(self.best_state["model"])

        self._save_history()
        return self.best_auc

    def _evaluate_lm_only(self, loader, use_prefix=False):
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch in loader:
                if use_prefix:
                    loss = self._forward_pretrain_batch(batch)
                else:
                    input_ids = batch["input_ids"].to(self.device)
                    attention_mask = batch["attention_mask"].to(self.device)
                    loss, _ = self.model.compute_lm_loss(input_ids, attention_mask)
                total_loss += loss.item()
        return total_loss / max(len(loader), 1)

    def _pretrain(self, train_loader, val_loader):
        self.logger.info(
            f"Fold {self.fold_id} | Stage-1 pretrain (LM on prefix timelines) for {self.pretrain_epochs} epochs"
        )
        best_val = float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(self.pretrain_epochs):
            self.model.train()
            total_loss = 0.0
            for batch in train_loader:
                self.pretrain_optimizer.zero_grad()
                loss = self._forward_pretrain_batch(batch)
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.pretrain_optimizer.step()
                total_loss += loss.item()

            train_loss = total_loss / max(len(train_loader), 1)
            val_loss = self._evaluate_lm_only(val_loader, use_prefix=True)
            self.logger.info(
                f"[Fold {self.fold_id}][Pretrain Ep {epoch:02d}] "
                f"Train Prefix-LM Loss: {train_loss:.4f} | Val Prefix-LM Loss: {val_loss:.4f}"
            )

            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if self.pretrain_patience > 0 and patience_counter >= self.pretrain_patience:
                    self.logger.info(
                        f"Stage-1 early stopping at epoch {epoch + 1} "
                        f"(patience={self.pretrain_patience})"
                    )
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.logger.info(f"Fold {self.fold_id} | Stage-1 pretrain completed.")

    def evaluate(self, loader):
        self.model.eval()
        total_loss = 0.0
        total_lm_loss = 0.0
        total_cls_loss = 0.0
        all_probs = []
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in loader:
                cls_logits, loss, batch_stats = self._forward_eval_batch(batch)
                total_loss += loss.item()
                total_lm_loss += batch_stats["lm_loss"]
                total_cls_loss += batch_stats["cls_loss"]

                probs = torch.softmax(cls_logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                all_probs.append(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch["label"].cpu().numpy())

        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_prob = np.vstack(all_probs) if all_probs else np.zeros((0, self.num_classes))
        metrics = compute_classification_metrics(y_true, y_pred, y_prob, self.num_classes)

        cm = metrics["ConfusionMatrix"]
        self.logger.info(f"Confusion Matrix:\n{cm}")

        denom = max(len(loader), 1)
        return (
            metrics,
            total_loss / denom,
            total_lm_loss / denom,
            total_cls_loss / denom,
        )

    def save_predictions(self, loader, meta_df):
        self.model.eval()
        all_probs = []
        all_preds = []
        all_labels = []
        all_idxs = []

        with torch.no_grad():
            for batch in loader:
                cls_logits, _, _ = self._forward_eval_batch(batch)
                probs = torch.softmax(cls_logits, dim=1)
                preds = torch.argmax(probs, dim=1)

                all_probs.append(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch["label"].cpu().numpy())
                all_idxs.extend(batch["idxs"].cpu().numpy())

        if not all_probs:
            return

        y_prob = np.vstack(all_probs)
        data = {
            "idx": all_idxs,
            "y_true": all_labels,
            "y_pred": all_preds,
        }
        for col_idx, col_name in enumerate(probability_columns(self.num_classes)):
            data[col_name] = y_prob[:, col_idx]
        df = pd.DataFrame(data)
        df = df.merge(meta_df, on="idx", how="left")
        out_path = os.path.join(self.pred_dir, f"preds_fold_{self.fold_id}.csv")
        df.to_csv(out_path, index=False)

    def _save_checkpoint(self):
        path = os.path.join(self.model_dir, f"{self.model_name}_fold_{self.fold_id}_best.pth")
        torch.save(self.best_state, path)
        self.logger.info(f"Saved best checkpoint to: {path}")

    def _save_history(self):
        hist_df = pd.DataFrame(self.history)
        hist_path = os.path.join(self.res_dir, f"history_fold_{self.fold_id}.csv")
        hist_df.to_csv(hist_path, index=False)

        if self.best_state:
            metrics = self.best_state["metrics"].copy()
            cm = metrics.pop("ConfusionMatrix", None)
            if cm is not None:
                self._save_confusion_matrix(cm)
            metrics_path = os.path.join(self.res_dir, f"metrics_fold_{self.fold_id}.json")
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)

    def _save_confusion_matrix(self, cm):
        cm_path = os.path.join(self.res_dir, f"confusion_matrix_fold_{self.fold_id}.csv")
        pd.DataFrame(cm, index=self.class_labels, columns=self.class_labels).to_csv(cm_path)

        plt.figure(figsize=(4, 4))
        plt.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.title(f"Confusion Matrix Fold {self.fold_id}")
        plt.colorbar()
        tick_marks = np.arange(self.num_classes)
        plt.xticks(tick_marks, self.class_labels)
        plt.yticks(tick_marks, self.class_labels)
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        img_path = os.path.join(self.res_dir, f"confusion_matrix_fold_{self.fold_id}.png")
        plt.savefig(img_path, dpi=200)
        plt.close()
