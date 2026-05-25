"""
Dataset, DataLoader, and evaluation metrics for CARER.

Reads: <output>/{train,val,test}.jsonl  (schema from step01_preprocess)
       <output>/rationales.jsonl        (schema from step03_rationales)
       <output>/icd9_vocab.json

Batch dict keys produced by collate_fn (match CARERModel.forward):
  icd_seq          (B, T, num_codes)    multi-hot
  lab_seq          (B, T, num_labs)     z-score normalised
  lab_mask         (B, T, num_labs)     1.0 if lab observed, 0.0 if missing
  time_intervals   (B, T, 1)           days between visits
  visit_mask       (B, T)              bool
  demo             (B, D)              [age_norm, gender(2), race(N)]
  reason_ids       (B, S)              tokenised rationale
  reason_mask      (B, S)
  targets          (B, C)
"""

import os
import json
from datetime import datetime
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


# ======================================================================
# Dataset
# ======================================================================

class CARERDataset(Dataset):
    def __init__(self, data_path: str, icd_vocab: dict,
                 lab_names: list, race_vocab: dict,
                 rationale_map: dict, task: str = "diagnosis",
                 max_visits: int = 50):
        self.icd_vocab = icd_vocab
        self.num_codes = len(icd_vocab)
        self.lab_name2idx = {n: i for i, n in enumerate(lab_names)}
        self.num_labs = len(lab_names)
        self.race_vocab = race_vocab
        self.rationale_map = rationale_map
        self.task = task
        self.max_visits = max_visits
        self.demo_dim = 1 + 2 + len(race_vocab)  # age + gender + race

        self.patients = []
        with open(data_path) as f:
            for line in f:
                self.patients.append(json.loads(line))

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, idx):
        p = self.patients[idx]
        visits = p["input_visits"][:self.max_visits]
        nv = len(visits)
        T = self.max_visits

        icd = np.zeros((T, self.num_codes), dtype=np.float32)
        lab = np.zeros((T, self.num_labs), dtype=np.float32)
        lab_mask = np.zeros((T, self.num_labs), dtype=np.float32)  # 1.0 if lab observed
        dt  = np.zeros((T, 1), dtype=np.float32)
        mask = np.zeros(T, dtype=bool)
        mask[:nv] = True

        for i, v in enumerate(visits):
            for c in v.get("icd9_codes", []):
                if c in self.icd_vocab:
                    icd[i, self.icd_vocab[c]] = 1.0
            for l in v.get("lab_values", []):
                if l["name"] in self.lab_name2idx:
                    idx = self.lab_name2idx[l["name"]]
                    lab[i, idx] = l.get("z_value", 0.0)
                    lab_mask[i, idx] = 1.0  # mark as observed

        # Time intervals:
        # Paper Appendix A specifies TWO different time encodings:
        #   ICD encoder (HiTANet): delta_t = days from visit t to LAST visit (reverse)
        #   Lab encoder (T-LSTM): elapsed time between consecutive visits (forward)
        # We compute both and let the model use the appropriate one.

        # Parse admit dates
        dates = []
        for v in visits:
            try:
                dates.append(datetime.strptime(v["admit_time"], "%Y-%m-%d"))
            except (ValueError, KeyError):
                dates.append(None)

        # Forward (consecutive) intervals for T-LSTM
        dt_forward = np.zeros((T, 1), dtype=np.float32)
        for i in range(1, nv):
            if dates[i] is not None and dates[i-1] is not None:
                dt_forward[i, 0] = max(0, (dates[i] - dates[i-1]).days)
            else:
                dt_forward[i, 0] = 30.0

        # Reverse intervals for HiTANet (days from visit t to last input visit)
        dt_reverse = np.zeros((T, 1), dtype=np.float32)
        if nv >= 2 and dates[-1] is not None:
            for i in range(nv):
                if dates[i] is not None:
                    dt_reverse[i, 0] = max(0, (dates[-1] - dates[i]).days)
                else:
                    dt_reverse[i, 0] = 30.0 * (nv - 1 - i)

        # Demographics from last input visit
        d = visits[-1].get("demographics", {}) if visits else {}
        age = d.get("age", 0) / 100.0
        gender = [1.0, 0.0] if d.get("gender") == "M" else [0.0, 1.0]
        race_vec = np.zeros(len(self.race_vocab), dtype=np.float32)
        r = d.get("race", "").upper()
        if r in self.race_vocab:
            race_vec[self.race_vocab[r]] = 1.0
        demo = np.concatenate([[age], gender, race_vec]).astype(np.float32)

        # Labels
        labels = p.get("labels", {})
        if self.task in {"heart_failure", "stroke"}:
            key = "heart_failure" if self.task == "heart_failure" else "stroke"
            tgt = np.array([labels.get(key, 0)], dtype=np.float32)
        else:
            tgt = np.zeros(self.num_codes, dtype=np.float32)
            for ci in labels.get("diagnosis_indices", []):
                if ci < self.num_codes:
                    tgt[ci] = 1.0

        rationale = self.rationale_map.get(str(p["patient_id"]),
                                           "No clinical reasoning available.")

        return {
            "icd_seq": torch.from_numpy(icd),
            "lab_seq": torch.from_numpy(lab),
            "lab_mask": torch.from_numpy(lab_mask),
            "time_intervals": torch.from_numpy(dt_reverse),   # for ICD encoder (HiTANet)
            "elapsed_time": torch.from_numpy(dt_forward),     # for Lab encoder (T-LSTM)
            "visit_mask": torch.from_numpy(mask),
            "demo": torch.from_numpy(demo),
            "targets": torch.from_numpy(tgt),
            "rationale_text": rationale,
        }


# ======================================================================
# Collate
# ======================================================================

def make_collate(tokenizer, max_reason_len=2048):
    def collate(batch):
        out = {
            "icd_seq":        torch.stack([s["icd_seq"]        for s in batch]),
            "lab_seq":        torch.stack([s["lab_seq"]        for s in batch]),
            "lab_mask":       torch.stack([s["lab_mask"]       for s in batch]),
            "time_intervals": torch.stack([s["time_intervals"] for s in batch]),
            "elapsed_time":   torch.stack([s["elapsed_time"]   for s in batch]),
            "visit_mask":     torch.stack([s["visit_mask"]     for s in batch]),
            "demo":           torch.stack([s["demo"]           for s in batch]),
            "targets":        torch.stack([s["targets"]        for s in batch]),
        }
        texts = [s["rationale_text"] for s in batch]
        enc = tokenizer(texts, padding=True, truncation=True,
                        max_length=max_reason_len, return_tensors="pt")
        out["reason_ids"]  = enc["input_ids"]
        out["reason_mask"] = enc["attention_mask"]
        return out
    return collate


# ======================================================================
# Loader factory
# ======================================================================

def build_loaders(cfg, tokenizer, task: str = None):
    """Return {split: DataLoader}, icd_vocab, race_vocab, demo_dim."""
    out_dir = cfg["paths"]["output"]
    task = task or cfg["training"]["task"]
    max_visits = cfg["preprocess"]["max_visits"]
    bs = cfg["training"]["batch_size"]
    nw = cfg["training"].get("num_workers", 0)

    with open(os.path.join(out_dir, "icd9_vocab.json")) as f:
        icd_vocab = json.load(f)

    lab_names = [item["name"] for item in cfg["preprocess"]["lab_items"]]

    # J1 FIX: build race_vocab from the TRAINING split only.
    # Using patients.jsonl (all splits) was a data-leakage risk: a race category
    # that appears only in test/val would expand demo_dim at inference but not at
    # training time, causing a silent shape inconsistency.  Building from train.jsonl
    # ensures the vocab — and therefore demo_dim — is fixed at training time and
    # applied consistently to val/test patients (unknown races get an all-zero
    # race vector, which the DemographicEncoder already handles gracefully).
    races = set()
    train_path = os.path.join(out_dir, "train.jsonl")
    with open(train_path) as f:
        for line in f:
            for v in json.loads(line).get("input_visits", []):
                r = v.get("demographics", {}).get("race", "")
                if r:
                    races.add(r.upper())
    race_vocab = {r: i for i, r in enumerate(sorted(races))}

    # Load rationales.
    # --no-rationale: skip loading entirely; every patient gets a fixed dummy.
    # Use this to verify the pipeline works before step03 finishes.
    # Fixed dummy (not random) keeps tokenisation deterministic across epochs.
    no_rationale = cfg.get("_no_rationale", False)
    rat_map = {}
    if no_rationale:
        print("  [--no-rationale] dummy string used for all patients")
    else:
        rat_path = os.path.join(out_dir, "rationales.jsonl")
        if os.path.exists(rat_path):
            skipped_blank = 0
            skipped_bad = 0
            with open(rat_path) as f:
                for line_no, line in enumerate(f, start=1):
                    raw = line.strip()
                    if not raw:
                        skipped_blank += 1
                        continue
                    try:
                        rec = json.loads(raw)
                    except json.JSONDecodeError:
                        skipped_bad += 1
                        continue

                    pid = rec.get("patient_id")
                    rationale = rec.get("rationale")
                    if pid is None or rationale is None:
                        skipped_bad += 1
                        continue
                    rat_map[str(pid)] = rationale

            msg = f"  Loaded {len(rat_map)} rationales"
            skipped_total = skipped_blank + skipped_bad
            if skipped_total:
                msg += f" | skipped {skipped_total} invalid line(s)"
                if skipped_bad:
                    msg += f" ({skipped_bad} malformed/incomplete)"
            print(msg)
        else:
            print(f"  No rationales found — dummy string used for all patients")

    collate = make_collate(tokenizer,
                           max_reason_len=cfg["training"].get("max_reason_tokens", 2048))
    loaders = {}
    for split in ["train", "val", "test"]:
        path = os.path.join(out_dir, f"{split}.jsonl")
        if not os.path.exists(path):
            continue
        ds = CARERDataset(path, icd_vocab, lab_names, race_vocab,
                          rat_map, task, max_visits)
        loaders[split] = DataLoader(ds, batch_size=bs,
                                    shuffle=(split == "train"),
                                    num_workers=nw, collate_fn=collate,
                                    pin_memory=True)
        print(f"  {split}: {len(ds)} patients, {len(loaders[split])} batches")

    demo_dim = 1 + 2 + len(race_vocab)
    return loaders, icd_vocab, race_vocab, demo_dim


# ======================================================================
# Metrics  (CARER paper Section 4.1)
# ======================================================================

def recall_at_k(y_true, y_score, k):
    rs = []
    for i in range(len(y_true)):
        pos = set(np.where(y_true[i] > 0)[0])
        if not pos:
            continue
        topk = set(np.argsort(y_score[i])[-k:])
        rs.append(len(pos & topk) / len(pos))
    return np.mean(rs) * 100 if rs else 0.0


def compute_metrics(y_true, y_score, task="diagnosis"):
    if task in {"heart_failure", "stroke"}:
        yt = y_true.ravel().astype(int)
        ys = y_score.ravel()
        yp = (ys >= 0.5).astype(int)
        try:
            auc = roc_auc_score(yt, ys) * 100
        except ValueError:
            auc = 0.0

        tn = int(((yt == 0) & (yp == 0)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        tp = int(((yt == 1) & (yp == 1)).sum())

        return {
            "AUC": round(auc, 2),
            "F1":  round(f1_score(yt, yp, average="weighted", zero_division=0) * 100, 2),
            "P":   round(precision_score(yt, yp, average="weighted", zero_division=0) * 100, 2),
            "R":   round(recall_score(yt, yp, average="weighted", zero_division=0) * 100, 2),
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
        }
    else:
        yp = (y_score >= 0.5).astype(int)
        if yp.sum() == 0:
            for i in range(len(y_score)):
                yp[i, np.argmax(y_score[i])] = 1
        return {
            "R@10": round(recall_at_k(y_true, y_score, 10), 2),
            "R@20": round(recall_at_k(y_true, y_score, 20), 2),
            "F1":   round(f1_score(y_true, yp, average="weighted", zero_division=0) * 100, 2),
        }