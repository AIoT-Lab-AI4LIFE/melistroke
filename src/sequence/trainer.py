import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import pandas as pd
import matplotlib.pyplot as plt

from src.sequence.classification_utils import (
    class_labels,
    compute_classification_metrics,
    probability_columns,
    resolve_task_num_classes,
)
from src.sequence.dataset import sequence_collate
from src.sequence.losses import build_classification_criterion


class SequenceTrainer:
    def __init__(
        self,
        model,
        train_ds,
        val_ds,
        config,
        logger,
        fold_id,
        output_dir,
        model_name="lstm",
        criterion=None,
    ):
        self.model = model
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.cfg = config
        self.logger = logger
        self.fold_id = fold_id
        self.model_name = model_name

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
        self.batch_size = int(train_cfg["batch_size"])
        self.epochs = int(train_cfg["epochs"])
        self.patience = int(train_cfg["early_stopping_patience"])
        self.num_classes = resolve_task_num_classes(
            config, fallback=int(config["model"].get("num_classes", 3))
        )
        self.class_labels = class_labels(self.num_classes)

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg.get("weight_decay", 1e-5)),
        )
        loss_cfg = config.get("loss", {})
        self.classification_loss_name = str(
            loss_cfg.get("classification_loss", train_cfg.get("classification_loss", "cross_entropy"))
        ).lower()
        self.focal_gamma = float(loss_cfg.get("focal_gamma", train_cfg.get("focal_gamma", 2.0)))
        self.criterion = criterion
        if self.criterion is None:
            class_weights = train_cfg.get("class_weights")
            if class_weights is not None and not torch.is_tensor(class_weights):
                class_weights = torch.tensor(class_weights, dtype=torch.float32)
            if class_weights is not None:
                class_weights = class_weights.to(self.device)
            self.criterion = build_classification_criterion(
                loss_name=self.classification_loss_name,
                class_weights=class_weights,
                focal_gamma=self.focal_gamma,
            )
        if isinstance(self.criterion, nn.Module):
            self.criterion = self.criterion.to(self.device)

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
            collate_fn=sequence_collate,
        )

    def _forward_batch(self, batch):
        x_seq = batch["seq"].to(self.device)
        lengths = batch["lengths"].to(self.device)
        labels = batch["label"].to(self.device)
        x_static = batch["static"]
        if x_static is not None:
            x_static = x_static.to(self.device)
        times = batch.get("times")
        if times is not None:
            times = times.to(self.device)
        note_seq = batch.get("note_seq")
        if note_seq is not None:
            note_seq = note_seq.to(self.device)
        forward_kwargs = {"times": times}
        if note_seq is not None:
            forward_kwargs["note_seq"] = note_seq
        try:
            outputs = self.model(x_seq, lengths, x_static, **forward_kwargs)
        except TypeError:
            forward_kwargs.pop("note_seq", None)
            outputs = self.model(x_seq, lengths, x_static, **forward_kwargs)
        if isinstance(outputs, tuple):
            logits = outputs[0]
            aux = outputs[1:]
        else:
            logits = outputs
            aux = None

        if getattr(self.criterion, "requires_aux", False):
            max_len = x_seq.size(1)
            mask = (torch.arange(max_len, device=self.device)[None, :] < lengths[:, None]).float()
            loss, *_ = self.criterion(logits, labels, aux[0], aux[1], mask)
        else:
            loss = self.criterion(logits, labels)
        return logits, loss

    def train(self):
        train_loader = self._get_loader(self.train_ds, shuffle=True)
        val_loader = self._get_loader(self.val_ds, shuffle=False)

        self.logger.info(
            f"Fold {self.fold_id} | Train: {len(self.train_ds)} | Val: {len(self.val_ds)}"
        )
        self.logger.info(
            f"Classification loss={self.classification_loss_name} | focal_gamma={self.focal_gamma}"
        )

        patience_counter = 0

        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0.0

            for batch in train_loader:
                self.optimizer.zero_grad()
                _, loss = self._forward_batch(batch)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()

            train_loss = total_loss / max(len(train_loader), 1)
            metrics, val_loss = self.evaluate(val_loader)

            log_msg = (
                f"[Fold {self.fold_id}][Ep {epoch:02d}] "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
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
                    "val_loss": val_loss,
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
                        f"Early stopping at epoch {epoch+1} (patience={self.patience})"
                    )
                    break

        if self.best_state:
            self.model.load_state_dict(self.best_state["model"])

        self._save_history()
        return self.best_auc

    def evaluate(self, loader):
        self.model.eval()
        total_loss = 0.0
        all_probs = []
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in loader:
                logits, loss = self._forward_batch(batch)
                total_loss += loss.item()

                if logits.dim() == 3:
                    last_idx = (batch["lengths"].to(self.device) - 1).clamp(min=0)
                    logits = logits[torch.arange(logits.size(0), device=self.device), last_idx]
                probs = torch.softmax(logits, dim=1)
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

        return metrics, total_loss / max(len(loader), 1)

    def save_predictions(self, loader, meta_df):
        self.model.eval()
        all_probs = []
        all_preds = []
        all_labels = []
        all_idxs = []

        with torch.no_grad():
            for batch in loader:
                logits, _ = self._forward_batch(batch)
                if logits.dim() == 3:
                    last_idx = (batch["lengths"].to(self.device) - 1).clamp(min=0)
                    logits = logits[torch.arange(logits.size(0), device=self.device), last_idx]
                probs = torch.softmax(logits, dim=1)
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
        path = os.path.join(
            self.model_dir, f"{self.model_name}_fold_{self.fold_id}_best.pth"
        )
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
