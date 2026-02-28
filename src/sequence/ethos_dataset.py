import numpy as np
import torch
from torch.utils.data import Dataset

from src.sequence.ethos_tokenizer import TokenizedSequenceSet


class EthosSequenceDataset(Dataset):
    def __init__(self, tokenized: TokenizedSequenceSet, meta_idx=None):
        self.input_ids = tokenized.input_ids.astype(np.int64)
        self.attention_mask = tokenized.attention_mask.astype(np.int64)
        self.prefix_ids = tokenized.prefix_ids.astype(np.int64)
        self.prefix_mask = tokenized.prefix_mask.astype(np.int64)
        self.labels = tokenized.labels.astype(np.int64)
        self.meta_idx = meta_idx

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        meta_idx = idx if self.meta_idx is None else int(self.meta_idx[idx])
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
            "prefix_ids": torch.tensor(self.prefix_ids[idx], dtype=torch.long),
            "prefix_mask": torch.tensor(self.prefix_mask[idx], dtype=torch.long),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
            "idx": meta_idx,
        }


def ethos_collate(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch], dim=0),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch], dim=0),
        "prefix_ids": torch.stack([b["prefix_ids"] for b in batch], dim=0),
        "prefix_mask": torch.stack([b["prefix_mask"] for b in batch], dim=0),
        "label": torch.stack([b["label"] for b in batch], dim=0),
        "idxs": torch.tensor([b["idx"] for b in batch], dtype=torch.long),
    }
