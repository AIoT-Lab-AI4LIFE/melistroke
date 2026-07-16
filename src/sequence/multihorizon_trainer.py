from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.sequence.dataset import sequence_collate
from src.sequence.ethos_dataset import ethos_collate
from src.sequence.gt_behrt_dataset import gt_behrt_collate
from src.sequence.kedgn_dataset import kedgn_collate
from src.sequence.multihorizon import (
    MaskedMultiHorizonBCELoss,
    build_prediction_frame,
    compute_multihorizon_metrics,
    compute_pos_weight,
    metrics_for_selection,
    save_multihorizon_metrics,
)


class MultiHorizonSequenceTrainer:
    def __init__(
        self,
        model,
        train_ds,
        val_ds,
        config: dict,
        logger,
        fold_id: int,
        output_dir: str,
        horizon_keys: list[str],
        model_name: str = "sequence",
    ):
        self.model = model
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.cfg = config
        self.logger = logger
        self.fold_id = int(fold_id)
        self.horizon_keys = list(horizon_keys)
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
        loss_cfg = config.get("loss", {})
        self.batch_size = int(train_cfg["batch_size"])
        self.epochs = int(train_cfg["epochs"])
        self.patience = int(train_cfg.get("early_stopping_patience", 5))
        self.grad_clip = float(train_cfg.get("grad_clip", 0.0))
        self.selection_metric = str(train_cfg.get("selection_metric", "macro_AUPRC"))
        self.threshold = float(train_cfg.get("threshold", 0.5))
        self.ode_lambda_1 = float(loss_cfg.get("lambda_1", 0.0))
        self.ode_lambda_2 = float(loss_cfg.get("lambda_2", 0.0))

        pos_weight = None
        pos_weight_cfg = train_cfg.get("pos_weight", "auto")
        if isinstance(pos_weight_cfg, str) and pos_weight_cfg.lower() == "auto":
            pos_weight = compute_pos_weight(train_ds.y, train_ds.y_mask)
            self.logger.info(f"Multi-horizon BCE pos_weight={pos_weight.round(4).tolist()}")
        elif pos_weight_cfg is not None:
            pos_weight = np.asarray(pos_weight_cfg, dtype=np.float32)
        self.criterion = MaskedMultiHorizonBCELoss(
            pos_weight=pos_weight,
            monotonic_weight=float(loss_cfg.get("monotonic_weight", train_cfg.get("monotonic_weight", 0.0))),
        ).to(self.device)

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg.get("weight_decay", 1e-5)),
        )
        self.best_score = -1.0
        self.best_state: dict[str, Any] | None = None
        self.history: list[dict] = []

    def _get_loader(self, dataset, shuffle: bool = False):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
            collate_fn=sequence_collate,
        )

    def _extract_logits_and_aux(self, outputs):
        if isinstance(outputs, dict):
            return outputs["logits"], outputs
        if isinstance(outputs, tuple):
            logits = outputs[0]
            return logits, {"tuple_aux": outputs[1:]}
        return outputs, {}

    def _last_step_logits(self, logits: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if logits.dim() != 3:
            return logits
        last_idx = (lengths - 1).clamp(min=0)
        return logits[torch.arange(logits.size(0), device=logits.device), last_idx]

    def _ode_aux_loss(self, aux: dict, lengths: torch.Tensor, seq_len: int) -> torch.Tensor:
        tuple_aux = aux.get("tuple_aux")
        if not tuple_aux or len(tuple_aux) < 2 or (self.ode_lambda_1 <= 0 and self.ode_lambda_2 <= 0):
            return lengths.new_zeros((), dtype=torch.float32).to(self.device)
        h_ode, attention_weights = tuple_aux[0], tuple_aux[1]
        mask = (torch.arange(seq_len, device=self.device)[None, :] < lengths[:, None]).float()
        total = h_ode.new_zeros(())
        if self.ode_lambda_1 > 0 and h_ode.size(1) > 1:
            h_diff = h_ode[:, 1:, :] - h_ode[:, :-1, :]
            mask_diff = mask[:, 1:] * mask[:, :-1]
            temp = ((h_diff ** 2).mean(dim=-1) * mask_diff).sum() / mask_diff.sum().clamp_min(1.0)
            total = total + self.ode_lambda_1 * temp
        if self.ode_lambda_2 > 0:
            reg = ((attention_weights ** 2).mean(dim=(2, 3)) * mask).sum() / mask.sum().clamp_min(1.0)
            total = total + self.ode_lambda_2 * reg
        return total

    def _forward_batch(self, batch):
        x_seq = batch["seq"].to(self.device)
        lengths = batch["lengths"].to(self.device)
        labels = batch["label"].to(self.device).float()
        label_mask = batch["label_mask"].to(self.device).float()
        x_static = batch["static"]
        if x_static is not None:
            x_static = x_static.to(self.device)
        times = batch.get("times")
        if times is not None:
            times = times.to(self.device)
        outputs = self.model(x_seq, lengths, x_static, times=times)
        logits, aux = self._extract_logits_and_aux(outputs)
        logits = self._last_step_logits(logits, lengths)
        cls_loss = self.criterion(logits, labels, label_mask)
        loss = cls_loss + self._ode_aux_loss(aux, lengths, seq_len=x_seq.size(1))
        return logits, loss

    def train(self):
        train_loader = self._get_loader(self.train_ds, shuffle=True)
        val_loader = self._get_loader(self.val_ds, shuffle=False)
        self.logger.info(
            f"Fold {self.fold_id} | train={len(self.train_ds)} | val={len(self.val_ds)} | "
            f"selection={self.selection_metric}"
        )
        patience_counter = 0
        for epoch in range(self.epochs):
            self.model.train()
            total = 0.0
            for batch in train_loader:
                self.optimizer.zero_grad()
                _, loss = self._forward_batch(batch)
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
                total += float(loss.item())
            train_loss = total / max(len(train_loader), 1)
            metrics, val_loss = self.evaluate(val_loader)
            score = metrics_for_selection(metrics, self.selection_metric)
            row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **metrics["macro"]}
            self.history.append(row)
            self.logger.info(
                f"[Fold {self.fold_id}][Ep {epoch:02d}] train={train_loss:.4f} "
                f"val={val_loss:.4f} macro_AUPRC={metrics['macro']['macro_AUPRC']:.4f} "
                f"macro_AUC={metrics['macro']['macro_AUC']:.4f}"
            )
            if score > self.best_score:
                self.best_score = score
                self.best_state = {"model": self.model.state_dict(), "metrics": metrics, "epoch": epoch}
                self._save_checkpoint()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    self.logger.info(f"Early stopping at epoch {epoch + 1} (patience={self.patience})")
                    break
        if self.best_state:
            self.model.load_state_dict(self.best_state["model"])
        self._save_history()
        return self.best_score

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        total_loss = 0.0
        all_scores, all_labels, all_masks = [], [], []
        for batch in loader:
            logits, loss = self._forward_batch(batch)
            total_loss += float(loss.item())
            all_scores.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(batch["label"].cpu().numpy())
            all_masks.append(batch["label_mask"].cpu().numpy())
        scores = np.vstack(all_scores) if all_scores else np.zeros((0, len(self.horizon_keys)), dtype=np.float32)
        labels = np.vstack(all_labels) if all_labels else np.zeros_like(scores)
        masks = np.vstack(all_masks) if all_masks else np.zeros_like(scores)
        metrics = compute_multihorizon_metrics(labels, masks, scores, self.horizon_keys, threshold=self.threshold)
        return metrics, total_loss / max(len(loader), 1)

    @torch.no_grad()
    def save_predictions(self, loader, meta_df: pd.DataFrame):
        self.model.eval()
        all_scores, all_labels, all_masks, all_idxs = [], [], [], []
        for batch in loader:
            logits, _ = self._forward_batch(batch)
            all_scores.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(batch["label"].cpu().numpy())
            all_masks.append(batch["label_mask"].cpu().numpy())
            all_idxs.extend(batch["idxs"].cpu().numpy().astype(np.int64).tolist())
        if not all_scores:
            return
        df = build_prediction_frame(
            idxs=np.asarray(all_idxs, dtype=np.int64),
            labels=np.vstack(all_labels),
            masks=np.vstack(all_masks),
            scores=np.vstack(all_scores),
            horizon_keys=self.horizon_keys,
            meta_df=meta_df,
            threshold=self.threshold,
        )
        df.to_csv(os.path.join(self.pred_dir, f"preds_fold_{self.fold_id}.csv"), index=False)

    def _save_checkpoint(self):
        path = os.path.join(self.model_dir, f"{self.model_name}_fold_{self.fold_id}_best.pth")
        torch.save(self.best_state, path)
        self.logger.info(f"Saved best checkpoint to: {path}")

    def _save_history(self):
        pd.DataFrame(self.history).to_csv(
            os.path.join(self.res_dir, f"history_fold_{self.fold_id}.csv"), index=False
        )
        if self.best_state:
            save_multihorizon_metrics(
                self.best_state["metrics"], self.res_dir, prefix="val", fold_id=self.fold_id
            )


class MultiHorizonEthosTrainer(MultiHorizonSequenceTrainer):
    def __init__(
        self,
        model,
        train_ds,
        val_ds,
        config: dict,
        logger,
        fold_id: int,
        output_dir: str,
        horizon_keys: list[str],
        model_name: str = "ethos_transformer",
    ):
        super().__init__(model, train_ds, val_ds, config, logger, fold_id, output_dir, horizon_keys, model_name)
        loss_cfg = config.get("loss", {})
        self.stage2_loss_mode = str(loss_cfg.get("stage2_loss_mode", "combined")).lower()
        self.stage2_cls_weight = float(loss_cfg.get("stage2_cls_weight", 1.0))
        self.stage2_lm_weight = float(loss_cfg.get("stage2_lm_weight", 0.1))
        self.pretrain_epochs = int(config["training"].get("pretrain_epochs", 0))
        self.pretrain_patience = int(config["training"].get("pretrain_patience", 0))

    def _get_loader(self, dataset, shuffle: bool = False):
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

    def _forward_batch(self, batch):
        prefix_ids = batch["prefix_ids"].to(self.device)
        prefix_mask = batch["prefix_mask"].to(self.device)
        labels = batch["label"].to(self.device).float()
        label_mask = batch["label_mask"].to(self.device).float()
        lm_loss, _ = self.model.compute_lm_loss(prefix_ids, prefix_mask)
        logits = self.model.classify_multihorizon_from_prefix(prefix_ids, prefix_mask)
        cls_loss = self.criterion(logits, labels, label_mask)
        return logits, self._combine_stage2_losses(lm_loss, cls_loss)

    def train(self):
        if self.pretrain_epochs <= 0:
            return super().train()
        train_loader = self._get_loader(self.train_ds, shuffle=True)
        val_loader = self._get_loader(self.val_ds, shuffle=False)
        best_val = float("inf")
        best_state = None
        patience_counter = 0
        pretrain_optimizer = AdamW(
            self.model.parameters(),
            lr=float(self.cfg["training"].get("pretrain_learning_rate", self.cfg["training"]["learning_rate"])),
            weight_decay=float(self.cfg["training"].get("pretrain_weight_decay", self.cfg["training"].get("weight_decay", 1e-5))),
        )
        self.logger.info(f"Fold {self.fold_id} | ETHOS prefix-LM pretrain epochs={self.pretrain_epochs}")
        for epoch in range(self.pretrain_epochs):
            self.model.train()
            total = 0.0
            for batch in train_loader:
                pretrain_optimizer.zero_grad()
                prefix_ids = batch["prefix_ids"].to(self.device)
                prefix_mask = batch["prefix_mask"].to(self.device)
                loss, _ = self.model.compute_lm_loss(prefix_ids, prefix_mask)
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                pretrain_optimizer.step()
                total += float(loss.item())
            val = 0.0
            self.model.eval()
            with torch.no_grad():
                for batch in val_loader:
                    prefix_ids = batch["prefix_ids"].to(self.device)
                    prefix_mask = batch["prefix_mask"].to(self.device)
                    loss, _ = self.model.compute_lm_loss(prefix_ids, prefix_mask)
                    val += float(loss.item())
            val = val / max(len(val_loader), 1)
            self.logger.info(f"[Fold {self.fold_id}][Pretrain Ep {epoch:02d}] val_prefix_lm={val:.4f}")
            if val < best_val:
                best_val = val
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if self.pretrain_patience > 0 and patience_counter >= self.pretrain_patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return super().train()


class MultiHorizonGTBEHRTTrainer(MultiHorizonSequenceTrainer):
    def _get_loader(self, dataset, shuffle: bool = False):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
            collate_fn=gt_behrt_collate,
        )

    def _forward_batch(self, batch):
        labels = batch["label"].to(self.device).float()
        label_mask = batch["label_mask"].to(self.device).float()
        outputs = self.model(
            node_ids=batch["node_ids"].to(self.device),
            node_type_ids=batch["node_type_ids"].to(self.device),
            node_mask=batch["node_mask"].to(self.device),
            visit_mask=batch["visit_mask"].to(self.device),
            age_ids=batch["age_ids"].to(self.device),
            time_ids=batch["time_ids"].to(self.device),
            type_ids=batch["type_ids"].to(self.device),
            pos_ids=batch["pos_ids"].to(self.device),
        )
        logits, _ = self._extract_logits_and_aux(outputs)
        loss = self.criterion(logits, labels, label_mask)
        return logits, loss

class MultiHorizonKEDGNTrainer(MultiHorizonSequenceTrainer):
    def _get_loader(self, dataset, shuffle: bool = False):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
            collate_fn=kedgn_collate,
        )

    def _forward_batch(self, batch):
        labels = batch["label"].to(self.device).float()
        label_mask = batch["label_mask"].to(self.device).float()
        static = batch.get("static")
        if static is not None:
            static = static.to(self.device)
        logits = self.model(
            values=batch["values"].to(self.device),
            observed_mask=batch["observed_mask"].to(self.device),
            lengths=batch["lengths"].to(self.device),
            avg_interval=batch["avg_interval"].to(self.device),
            times=batch["times"].to(self.device),
            static=static,
        )
        loss = self.criterion(logits, labels, label_mask)
        return logits, loss

