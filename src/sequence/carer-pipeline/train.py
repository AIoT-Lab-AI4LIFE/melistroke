"""
Step 04 — Train CARER Model

Training loop referencing Chet (Lu et al., AAAI 2022):
  - AdamW + cosine LR schedule
  - Early stopping on validation metric
  - Gradient clipping
  - Best-model checkpointing

Input:  <o>/{train,val,test}.jsonl  +  <o>/rationales.jsonl
Output: checkpoints/best_<task>.pt

Usage:
  python train.py                          # diagnosis task (default)
  python train.py --task heart_failure     # heart failure task
  python train.py --resume checkpoints/best_diagnosis.pt
"""

import os
import sys
import json
import time
import argparse

import torch
import numpy as np
import yaml
from tqdm import tqdm

from models.carer import CARERModel
from models.losses import CARERLoss
from utils import build_loaders, compute_metrics


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(model, loader, criterion, optimiser, device, grad_clip):
    model.train()
    tot = cls = ali = nb = 0
    for batch in tqdm(loader, desc="  train", leave=False):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        optimiser.zero_grad()
        out = model(batch)
        loss = criterion(out["logits"], batch["targets"], out["z_e"], out["z_r"])
        loss["total"].backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimiser.step()
        tot += loss["total"].item(); cls += loss["cls"].item()
        ali += loss["align"].item(); nb += 1
    return {k: v/max(nb,1) for k, v in
            [("loss", tot), ("cls", cls), ("align", ali)]}


@torch.no_grad()
def evaluate(model, loader, criterion, device, task):
    model.eval()
    tot = nb = 0; all_tgt = []; all_sc = []
    for batch in tqdm(loader, desc="  eval", leave=False):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        out = model(batch)
        loss = criterion(out["logits"], batch["targets"], out["z_e"], out["z_r"])
        tot += loss["total"].item(); nb += 1
        all_sc.append(torch.sigmoid(out["logits"]).cpu().numpy())
        all_tgt.append(batch["targets"].cpu().numpy())
    metrics = compute_metrics(np.concatenate(all_tgt), np.concatenate(all_sc), task)
    metrics["loss"] = tot / max(nb, 1)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--task", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-rationale", action="store_true",
                    help="Replace all rationales with a dummy string. "
                         "Use to verify the pipeline before step03 finishes.")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg["_no_rationale"] = getattr(args, "no_rationale", False)
    tc = cfg["training"]
    mc = cfg["model"]
    task = args.task or tc["task"]
    device = tc["device"]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    set_seed(tc["seed"])

    print(f"Task: {task}  Device: {device}")

    # DataLoaders
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(mc["clinical_longformer"])
    loaders, icd_vocab, race_vocab, demo_dim = build_loaders(cfg, tokenizer, task=task)

    num_classes = 1 if task in {"heart_failure", "stroke"} else len(icd_vocab)

    # Model
    model = CARERModel(
        num_icd_codes=len(icd_vocab),
        num_lab_items=len(cfg["preprocess"]["lab_items"]),
        demo_input_dim=demo_dim,
        num_classes=num_classes,
        embed_dim=mc["icd_embed_dim"],  # all structured encoders use same dim
        hidden_dim=mc["hidden_dim"],
        dropout=mc["dropout"], longformer_name=mc["clinical_longformer"],
        max_visits=cfg["preprocess"]["max_visits"],
        freeze_reason_layers=mc.get("freeze_reason_layers", 9),
    ).to(device)

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {n_total:,} total, {n_train:,} trainable")

    # Task-specific LR (Paper Appendix F)
    lr = tc.get("lr_diagnosis", tc["lr"]) if task == "diagnosis" else tc.get("lr_stroke", tc["lr"]) if task == "stroke" else tc["lr"]

    criterion = CARERLoss(gamma=tc["gamma"])
    optimiser = torch.optim.AdamW(model.parameters(),
                                  lr=lr, weight_decay=tc["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=tc["epochs"], eta_min=1e-6)

    ckpt_dir = cfg["paths"]["checkpoints"]
    os.makedirs(ckpt_dir, exist_ok=True)
    start_epoch = 0; best_metric = -1e9

    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model_state_dict"])
        optimiser.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = ck.get("epoch", 0) + 1
        best_metric = ck.get("best_metric", -1e9)
        print(f"Resumed from epoch {start_epoch}")

    patience_counter = 0
    history = []

    for epoch in range(start_epoch, tc["epochs"]):
        t0 = time.time()
        print(f"\nEpoch {epoch+1}/{tc['epochs']}")

        if "train" in loaders:
            tm = train_epoch(model, loaders["train"], criterion, optimiser,
                             device, tc["grad_clip"])
            print(f"  Train loss={tm['loss']:.4f}  cls={tm['cls']:.4f}  "
                  f"align={tm['align']:.4f}")

        vm = {}
        if "val" in loaders:
            vm = evaluate(model, loaders["val"], criterion, device, task)
            metric_key = "F1" if task in {"heart_failure", "stroke"} else "R@20"
            cur = vm.get(metric_key, 0)
            print(f"  Val  loss={vm['loss']:.4f}  " +
                  "  ".join(f"{k}={v}" for k, v in vm.items() if k != "loss"))

            if cur > best_metric:
                best_metric = cur; patience_counter = 0
                torch.save({"epoch": epoch,
                             "model_state_dict": model.state_dict(),
                             "optimizer_state_dict": optimiser.state_dict(),
                             "best_metric": best_metric, "config": cfg},
                            os.path.join(ckpt_dir, f"best_{task}.pt"))
                print(f"  ★ New best ({metric_key}={cur})")
            else:
                patience_counter += 1
                print(f"  No improvement ({patience_counter}/{tc['patience']})")

        scheduler.step()
        history.append({"epoch": epoch+1, "train": tm if "train" in loaders else {},
                        "val": vm, "time": round(time.time()-t0, 1)})

        if patience_counter >= tc["patience"]:
            print("Early stopping"); break

    # Final test
    best_path = os.path.join(ckpt_dir, f"best_{task}.pt")
    if os.path.exists(best_path):
        model.load_state_dict(
            torch.load(best_path, map_location=device)["model_state_dict"])

    if "test" in loaders:
        tm = evaluate(model, loaders["test"], criterion, device, task)
        print(f"\n{'='*50}\nTest results ({task}):")
        for k, v in tm.items():
            if k != "loss":
                print(f"  {k}: {v}")

    with open(os.path.join(ckpt_dir, f"history_{task}.json"), "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()