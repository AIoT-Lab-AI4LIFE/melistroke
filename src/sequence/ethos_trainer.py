import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.sequence.ethos_dataset import ethos_collate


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
        self.batch_size = int(train_cfg["batch_size"])
        self.epochs = int(train_cfg["epochs"])
        self.patience = int(train_cfg["early_stopping_patience"])
        self.grad_clip = float(train_cfg.get("grad_clip", 0.0))
        self.pretrain_epochs = int(train_cfg.get("pretrain_epochs", 0))
        self.pretrain_patience = int(train_cfg.get("pretrain_patience", 0))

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

    def _forward_train_batch(self, batch):
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        loss, _ = self.model.compute_lm_loss(input_ids, attention_mask)
        return loss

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

        loss, _ = self.model.compute_lm_loss(input_ids, attention_mask)
        cls_logits = self.model.classify_from_prefix(
            prefix_ids=prefix_ids,
            prefix_mask=prefix_mask,
            label_token_ids=self.label_token_ids,
        )
        return cls_logits, loss

    def train(self):
        train_loader = self._get_loader(self.train_ds, shuffle=True)
        val_loader = self._get_loader(self.val_ds, shuffle=False)

        self.logger.info(
            f"Fold {self.fold_id} | Train: {len(self.train_ds)} | Val: {len(self.val_ds)}"
        )

        if self.pretrain_epochs > 0:
            self._pretrain(train_loader, val_loader)

        patience_counter = 0
        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0.0

            for batch in train_loader:
                self.optimizer.zero_grad()
                loss = self._forward_train_batch(batch)
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
                total_loss += loss.item()

            train_loss = total_loss / max(len(train_loader), 1)
            metrics, val_loss = self.evaluate(val_loader)

            log_msg = (
                f"[Fold {self.fold_id}][Ep {epoch:02d}] "
                f"Train LM Loss: {train_loss:.4f} | Val LM Loss: {val_loss:.4f} | "
                f"AUC: {metrics['AUC']:.4f} | F1: {metrics['F1']:.4f} | "
                f"Acc: {metrics['Accuracy']:.4f} | "
                f"Precision: {metrics['Precision']:.4f} | Recall: {metrics['Recall']:.4f}"
            )
            self.logger.info(log_msg)

            self.history.append(
                {
                    "epoch": epoch,
                    "train_lm_loss": train_loss,
                    "val_lm_loss": val_loss,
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
        all_probs = []
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in loader:
                cls_logits, loss = self._forward_eval_batch(batch)
                total_loss += loss.item()

                probs = torch.softmax(cls_logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                all_probs.append(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch["label"].cpu().numpy())

        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_prob = np.vstack(all_probs) if all_probs else np.zeros((0, 3))

        if len(y_true) > 0:
            try:
                auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
            except Exception:
                auc = 0.0
        else:
            auc = 0.0

        metrics = {
            "AUC": auc,
            "F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        }

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        self.logger.info(f"Confusion Matrix:\n{cm}")
        metrics["ConfusionMatrix"] = cm

        return metrics, total_loss / max(len(loader), 1)

    def save_predictions(self, loader, meta_df):
        self.model.eval()
        all_probs = []
        all_preds = []
        all_labels = []
        all_idxs = []

        with torch.no_grad():
            for batch in loader:
                cls_logits, _ = self._forward_eval_batch(batch)
                probs = torch.softmax(cls_logits, dim=1)
                preds = torch.argmax(probs, dim=1)

                all_probs.append(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch["label"].cpu().numpy())
                all_idxs.extend(batch["idxs"].cpu().numpy())

        if not all_probs:
            return

        y_prob = np.vstack(all_probs)
        df = pd.DataFrame(
            {
                "idx": all_idxs,
                "y_true": all_labels,
                "y_pred": all_preds,
                "prob_0": y_prob[:, 0],
                "prob_1": y_prob[:, 1],
                "prob_2": y_prob[:, 2],
            }
        )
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
        pd.DataFrame(cm, index=[0, 1, 2], columns=[0, 1, 2]).to_csv(cm_path)

        plt.figure(figsize=(4, 4))
        plt.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.title(f"Confusion Matrix Fold {self.fold_id}")
        plt.colorbar()
        tick_marks = np.arange(3)
        plt.xticks(tick_marks, [0, 1, 2])
        plt.yticks(tick_marks, [0, 1, 2])
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        img_path = os.path.join(self.res_dir, f"confusion_matrix_fold_{self.fold_id}.png")
        plt.savefig(img_path, dpi=200)
        plt.close()
