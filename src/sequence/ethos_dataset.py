import numpy as np
import torch
from torch.utils.data import Dataset

from src.sequence.ethos_tokenizer import TokenizedSequenceSet


class EthosSequenceDataset(Dataset):
    def __init__(
        self,
        tokenized: TokenizedSequenceSet,
        meta_idx=None,
        note_seq=None,
        visit_lengths=None,
        labels=None,
        label_mask=None,
    ):
        self.input_ids = tokenized.input_ids.astype(np.int64)
        self.attention_mask = tokenized.attention_mask.astype(np.int64)
        self.prefix_ids = tokenized.prefix_ids.astype(np.int64)
        self.prefix_mask = tokenized.prefix_mask.astype(np.int64)
        raw_labels = tokenized.labels if labels is None else labels
        self.labels = np.asarray(raw_labels)
        if self.labels.ndim == 1:
            self.labels = self.labels.astype(np.int64)
        else:
            self.labels = self.labels.astype(np.float32)
        self.label_mask = None if label_mask is None else np.asarray(label_mask).astype(np.float32)
        self.y = self.labels
        self.y_mask = self.label_mask
        self.meta_idx = meta_idx
        self.note_seq = None if note_seq is None else note_seq.astype(np.float32)
        self.visit_lengths = None if visit_lengths is None else visit_lengths.astype(np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        meta_idx = idx if self.meta_idx is None else int(self.meta_idx[idx])
        item = {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
            "prefix_ids": torch.tensor(self.prefix_ids[idx], dtype=torch.long),
            "prefix_mask": torch.tensor(self.prefix_mask[idx], dtype=torch.long),
            "label": torch.tensor(
                self.labels[idx],
                dtype=torch.long if self.labels.ndim == 1 else torch.float32,
            ),
            "idx": meta_idx,
        }
        if self.label_mask is not None:
            item["label_mask"] = torch.tensor(self.label_mask[idx], dtype=torch.float32)
        else:
            item["label_mask"] = None
        if self.note_seq is not None:
            item["note_seq"] = torch.tensor(self.note_seq[idx], dtype=torch.float32)
        else:
            item["note_seq"] = None
        if self.visit_lengths is not None:
            item["visit_lengths"] = torch.tensor(self.visit_lengths[idx], dtype=torch.long)
        else:
            item["visit_lengths"] = None
        return item


def ethos_collate(batch):
    note_list = [b.get("note_seq") for b in batch]
    if note_list[0] is None:
        note_seq = None
    else:
        note_seq = torch.stack(note_list, dim=0)

    length_list = [b.get("visit_lengths") for b in batch]
    if length_list[0] is None:
        visit_lengths = None
    else:
        visit_lengths = torch.stack(length_list, dim=0)

    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch], dim=0),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch], dim=0),
        "prefix_ids": torch.stack([b["prefix_ids"] for b in batch], dim=0),
        "prefix_mask": torch.stack([b["prefix_mask"] for b in batch], dim=0),
        "note_seq": note_seq,
        "visit_lengths": visit_lengths,
        "label": torch.stack([b["label"] for b in batch], dim=0),
        "label_mask": (
            None
            if batch[0].get("label_mask") is None
            else torch.stack([b["label_mask"] for b in batch], dim=0)
        ),
        "idxs": torch.tensor([b["idx"] for b in batch], dtype=torch.long),
    }
