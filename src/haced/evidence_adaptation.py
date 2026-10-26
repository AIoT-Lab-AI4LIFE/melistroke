"""Opt-in M2A: small evidence update around an immutable M1/M2H source.

No changes to the legacy HACED model or its checkpoint schema. The encoder,
GRU, gate and embeddings remain frozen AND in eval mode. The cached boundary
is before evidence, not the already-pooled M2H representation.
"""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

VERSION = "haced_evidence_adaptation_v1"
EVIDENCE_PREFIXES = ("evidence.chronic_attn.", "evidence.residual_proj.",
                     "evidence.acute_attn.", "evidence.acute_decay")
CONTEXT_KEYS = ("visit_states", "base_state", "visit_mask", "recency_days", "hist_features", "has_any_note")


class ProbeReadout(nn.Module):
    def __init__(self, source):
        super().__init__()
        if not source.supported.all():
            raise ValueError("Every adapted horizon needs a supported original head.")
        # Float64 matches the original sklearn readout; the backbone stays FP32.
        self.register_buffer("mean", torch.as_tensor(source.mean.copy()))
        self.register_buffer("scale", torch.as_tensor(source.scale.copy()))
        self.coef = nn.Parameter(torch.as_tensor(source.coef.copy()))
        self.intercept = nn.Parameter(torch.as_tensor(source.intercept.copy()))

    def forward(self, features):
        return (((features.double()-self.mean)/self.scale)*self.coef).sum(-1)+self.intercept


class EvidenceAdapter(nn.Module):
    def __init__(self, backbone, readout, active):
        super().__init__()
        if backbone.prediction_head != "bce" or backbone.functional_ablation != "full":
            raise ValueError("M2A needs the original full M1 BCE model.")
        self.backbone = backbone
        self.active = tuple(active)
        backbone.requires_grad_(False)
        for name, parameter in backbone.named_parameters():
            if name.startswith(EVIDENCE_PREFIXES):
                parameter.requires_grad_(True)
        self.readout = ProbeReadout(readout)
        self._initial = {name: p.detach().clone() for name, p in self.named_parameters() if p.requires_grad}
        self._frozen_versions = {name: p._version for name, p in self.named_parameters() if not p.requires_grad}
        self.train(False)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # requires_grad=False alone would not disable dropout.
        for name in ("chronic_attn", "residual_proj", "acute_attn"):
            getattr(self.backbone.evidence, name).train(mode)
        self.readout.train(mode)
        return self

    def encode(self, batch):
        with torch.no_grad():
            encoded = self.backbone._encode_patient_state(batch, batch["time_intervals"])
        return {"visit_states": encoded["visit_fused"].detach(), "base_state": encoded["base_state"].detach(),
                "visit_mask": batch["visit_mask"].bool(), "recency_days": batch["time_intervals"].squeeze(-1),
                "hist_features": batch["target_like_features"], "has_any_note": batch["has_any_note"].view(-1)}

    def features(self, context):
        x = context["visit_states"]
        target = self.backbone.target_embedding(torch.zeros(len(x), dtype=torch.long, device=x.device))
        evidence = self.backbone.evidence(**{k: context[k] for k in CONTEXT_KEYS}, target_embedding=target)
        return self.backbone._head_inputs(evidence, target)

    def forward(self, context):
        return self.readout(self.features(context)[:, self.active])

    def anchor_loss(self, evidence_weight, head_weight):
        terms = []
        for name, p in self.named_parameters():
            if p.requires_grad:
                weight = head_weight if name.startswith("readout.") else evidence_weight
                terms.append(weight*(p-self._initial[name].to(p)).square().sum())
        return sum(terms)

    def trainable_state(self):
        return {name: p.detach().cpu().clone() for name, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state(self, state):
        parameters = dict(self.named_parameters())
        if set(state) != set(self._initial):
            raise ValueError("Adaptation parameter schema changed.")
        with torch.no_grad():
            for name, value in state.items():
                if value.shape != parameters[name].shape or not torch.isfinite(value).all():
                    raise ValueError("Invalid adaptation checkpoint tensor.")
                parameters[name].copy_(value)

    def assert_frozen(self):
        for name, p in self.named_parameters():
            if name in self._frozen_versions and (p.requires_grad or p.grad is not None or p._version != self._frozen_versions[name]):
                raise RuntimeError(f"Frozen parameter changed: {name}")
        if ((self.backbone.note_enc is not None and self.backbone.note_enc.training)
                or self.backbone.struct_enc.training or self.backbone.evidence.gate.training):
            raise RuntimeError("A frozen encoder/gate entered training mode.")


def pack_contexts(batches, metadata):
    """Retain ORIGINAL source batch widths: legacy time features depend on V.

    Epochs shuffle whole source microbatches, never re-pad individual patients.
    The encoder is run once, and all evidence updates use the same boundary.
    """
    widths = [b["visit_states"].shape[1] for b in batches]
    sizes = [len(b["base_state"]) for b in batches]
    if sum(sizes) != len(metadata["idx"]):
        raise ValueError("Context/metadata sample count mismatch.")
    n, vmax = sum(sizes), max(widths)
    result = {"batch_ptr": np.r_[0, np.cumsum(sizes)], "batch_width": np.asarray(widths)}
    for key in CONTEXT_KEYS:
        sample = np.asarray(batches[0][key])
        shape = (n, vmax, *sample.shape[2:]) if key in {"visit_states", "visit_mask", "recency_days", "hist_features"} else (n, *sample.shape[1:])
        result[key] = np.zeros(shape, dtype=sample.dtype)
        offset = 0
        for batch, size, width in zip(batches, sizes, widths):
            if len(shape) >= 2 and key in {"visit_states", "visit_mask", "recency_days", "hist_features"}:
                result[key][offset:offset+size, :width] = batch[key]
            else:
                result[key][offset:offset+size] = batch[key]
            offset += size
    result.update({k: metadata[k] for k in ("idx", "sample_id", "patient_id", "labels", "masks",
                                          "prior_acute", "history_length", "has_labs")})
    validate_contexts(result)
    return result


def validate_contexts(cache):
    n = len(cache["idx"])
    ptr, widths = cache["batch_ptr"], cache["batch_width"]
    if ptr[0] != 0 or ptr[-1] != n or len(ptr) != len(widths)+1 or (np.diff(ptr) <= 0).any():
        raise ValueError("Invalid source batch boundaries.")
    if (widths < 1).any() or (widths > cache["visit_states"].shape[1]).any():
        raise ValueError("Invalid source batch padding widths.")
    if len(np.unique(cache["idx"])) != n or len(np.unique(cache["sample_id"])) != n:
        raise ValueError("Duplicate context samples.")
    for key in CONTEXT_KEYS:
        if len(cache[key]) != n or not np.isfinite(cache[key]).all():
            raise ValueError(f"Wrong/nonfinite context: {key}")
    for key in ("labels", "masks", "visit_mask"):
        if not np.isin(cache[key], [0, 1]).all():
            raise ValueError("Nonbinary context supervision/mask.")
    if cache["labels"].shape != cache["masks"].shape or (cache["recency_days"] < 0).any():
        raise ValueError("Invalid context labels/time.")
    for i, width in enumerate(widths):
        a, b = ptr[i:i+2]
        if not cache["visit_mask"][a:b, :width].any(1).all() or cache["visit_mask"][a:b, width:].any():
            raise ValueError("Source padding widths do not contain the visits.")


def context_batches(cache, device, order=None):
    order = range(len(cache["batch_width"])) if order is None else order
    for i in order:
        a, b = cache["batch_ptr"][i:i+2]; width = cache["batch_width"][i]
        context = {}
        for key in CONTEXT_KEYS:
            array = cache[key][a:b]
            if key in {"visit_states", "visit_mask", "recency_days", "hist_features"}:
                array = array[:, :width]
            context[key] = torch.as_tensor(np.ascontiguousarray(array), device=device)
        yield context, cache["labels"][a:b], cache["masks"][a:b]


def predict(adapter, cache):
    adapter.eval(); device = next(adapter.parameters()).device
    with torch.no_grad():
        z = np.concatenate([adapter(c).cpu().numpy() for c, _, _ in context_batches(cache, device)])
    if not np.isfinite(z).all():
        raise RuntimeError("Nonfinite adaptation prediction.")
    return z


def ranking(cache, logits):
    ap, auc = [], []
    for j in range(logits.shape[1]):
        take = cache["masks"][:, j].astype(bool); y = cache["labels"][take, j]
        if np.unique(y).size == 2:
            ap.append(average_precision_score(y, logits[take, j])); auc.append(roc_auc_score(y, logits[take, j]))
    if not ap:
        raise ValueError("No two-class validation horizon.")
    return float(np.mean(ap)), float(np.mean(auc))


def atomic_torch(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = handle.name
    try:
        torch.save(payload, temporary); os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class AdaptationTrainer:
    """Only TRAIN is differentiated and only VAL chooses epochs. No test arg."""
    def __init__(self, adapter, train, val, settings, output, contract, logger):
        self.adapter, self.train, self.val, self.settings = adapter, train, val, settings
        self.output, self.contract, self.logger = Path(output), contract, logger
        self.adapter._initial = {name: value.to(dict(adapter.named_parameters())[name])
                                 for name, value in adapter._initial.items()}
        self.best_path = self.output/"best.pth"; self.last_path = self.output/"last.pth"
        self.rng = np.random.default_rng(int(settings["seed"]))
        self.validation_logits = {}
        evi, head = [], []
        for name, p in adapter.named_parameters():
            if p.requires_grad:
                (head if name.startswith("readout.") else evi).append(p)
        self.optimizer = torch.optim.AdamW([{"params": evi, "lr": settings["evidence_learning_rate"]},
                                           {"params": head, "lr": settings["head_learning_rate"]}], weight_decay=0.)
        observed = train["masks"].mean(0)
        if (observed <= 0).any():
            raise ValueError("All adapted horizons need training observations.")
        self.observed = torch.as_tensor(observed, device=next(adapter.parameters()).device)

    def _save(self, path, epoch, best_epoch, best_score, baseline_score, patience, history):
        atomic_torch(path, {"version": VERSION, "contract": self.contract,
            "adapted_state": self.adapter.trainable_state(), "optimizer": self.optimizer.state_dict(),
            "epoch": epoch, "best_epoch": best_epoch, "best_score": best_score,
            "baseline_score": baseline_score, "patience": patience, "history": history,
            "validation_logits": {k: torch.from_numpy(v.copy()) for k, v in self.validation_logits.items()},
            "numpy_rng": deepcopy(self.rng.bit_generator.state), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None})

    def fit(self, *, resume=False, stop_after_epoch=None):
        cfg, model = self.settings, self.adapter
        start, best_epoch, patience, history = 1, 0, 0, []
        if resume and self.last_path.exists():
            state = torch.load(self.last_path, map_location="cpu", weights_only=False)
            if state.get("version") != VERSION or state["contract"] != self.contract:
                raise ValueError("Adaptation resume source/config/folds changed.")
            model.load_trainable_state(state["adapted_state"]); self.optimizer.load_state_dict(state["optimizer"])
            self.rng.bit_generator.state = state["numpy_rng"]; torch.set_rng_state(state["torch_rng"])
            if state["cuda_rng"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(state["cuda_rng"])
            start = state["epoch"]+1; best_epoch = state["best_epoch"]; patience = state["patience"]
            best_score, baseline_score, history = state["best_score"], state["baseline_score"], state["history"]
            self.validation_logits = {k: v.numpy().copy() for k, v in state["validation_logits"].items()}
            self.logger.info("Exact resume epoch=%s best=%s", start, best_epoch)
        else:
            if self.best_path.exists() or self.last_path.exists():
                raise FileExistsError("Existing adaptation checkpoints; pass --resume or use a new output directory.")
            self.validation_logits[0] = predict(model, self.val)
            baseline_score, baseline_auc = ranking(self.val, self.validation_logits[0]); best_score = baseline_score
            history.append({"epoch": 0, "val_AP": baseline_score, "val_AUC": baseline_auc, "selected": True})
            self._save(self.best_path, 0, 0, best_score, baseline_score, 0, history)
            self._save(self.last_path, 0, 0, best_score, baseline_score, 0, history)
        for epoch in range(start, int(cfg["epochs"])+1):
            if patience >= int(cfg["patience"]):
                break
            model.train(); self.optimizer.zero_grad(set_to_none=True)
            order = self.rng.permutation(len(self.train["batch_width"]))
            n_window, steps, data_sum, n_seen = 0, 0, 0., 0
            for i, (context, labels, masks) in enumerate(context_batches(self.train, next(model.parameters()).device, order)):
                z = model(context)
                y = torch.as_tensor(labels, device=z.device, dtype=z.dtype)
                m = torch.as_tensor(masks, device=z.device, dtype=z.dtype)
                # Inverse observation probability, NOT inverse class prevalence:
                # an unbiased minibatch estimate of mean per-horizon TRAIN BCE.
                data = (F.binary_cross_entropy_with_logits(z, y, reduction="none")*m/self.observed).sum()/z.shape[1]
                if not torch.isfinite(data):
                    raise RuntimeError("Nonfinite adaptation loss.")
                data.backward(); n_window += len(z); n_seen += len(z); data_sum += data.item()
                if (i+1) % int(cfg["gradient_accumulation_steps"]) == 0 or i+1 == len(order):
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad.div_(n_window)
                    anchor = model.anchor_loss(cfg["evidence_anchor_weight"], cfg["head_anchor_weight"])
                    anchor.backward()
                    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg["grad_clip"])
                    if not torch.isfinite(norm):
                        raise RuntimeError("Nonfinite adaptation gradient.")
                    self.optimizer.step(); self.optimizer.zero_grad(set_to_none=True); n_window = 0; steps += 1
            model.assert_frozen()
            self.validation_logits[epoch] = predict(model, self.val)
            score, auc = ranking(self.val, self.validation_logits[epoch])
            selected = score > best_score+float(cfg["selection_min_delta"])
            if selected:
                best_score, best_epoch, patience = score, epoch, 0
            else:
                patience += 1
            history.append({"epoch": epoch, "train_BCE": data_sum/n_seen, "val_AP": score, "val_AUC": auc,
                            "selected": selected, "optimizer_steps": steps})
            self.logger.info("epoch=%02d BCE=%.5f val_AP=%.5f val_AUC=%.5f gain_vs_initial=%+.5f selected=%s patience=%s",
                             epoch, data_sum/n_seen, score, auc, score-baseline_score, selected, patience)
            if selected:
                self._save(self.best_path, epoch, best_epoch, best_score, baseline_score, patience, history)
            self._save(self.last_path, epoch, best_epoch, best_score, baseline_score, patience, history)
            if stop_after_epoch is not None and epoch >= stop_after_epoch:
                return history  # Test-only interruption hook; deliberately no test evaluation.
        best = torch.load(self.best_path, map_location="cpu", weights_only=False)
        if best["contract"] != self.contract:
            raise ValueError("Best checkpoint source/config differs.")
        model.load_trainable_state(best["adapted_state"]); model.eval(); model.assert_frozen()
        return history
