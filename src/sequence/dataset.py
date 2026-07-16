import numpy as np
import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    def __init__(
        self,
        X_seq,
        lengths,
        y,
        X_static=None,
        meta_idx=None,
        times=None,
        X_note=None,
        y_mask=None,
    ):
        self.X_seq = X_seq.astype(np.float32)
        self.lengths = lengths.astype(np.int64)
        self.y = np.asarray(y)
        if self.y.ndim == 1:
            self.y = self.y.astype(np.int64)
        else:
            self.y = self.y.astype(np.float32)
        self.y_mask = None if y_mask is None else np.asarray(y_mask).astype(np.float32)
        self.X_static = None if X_static is None else X_static.astype(np.float32)
        self.meta_idx = meta_idx
        self.times = None if times is None else times.astype(np.float32)
        self.X_note = None if X_note is None else X_note.astype(np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        meta_idx = idx if self.meta_idx is None else int(self.meta_idx[idx])
        item = {
            "seq": torch.tensor(self.X_seq[idx], dtype=torch.float32),
            "length": torch.tensor(self.lengths[idx], dtype=torch.long),
            "label": torch.tensor(
                self.y[idx],
                dtype=torch.long if self.y.ndim == 1 else torch.float32,
            ),
            "idx": meta_idx,
        }
        if self.y_mask is not None:
            item["label_mask"] = torch.tensor(self.y_mask[idx], dtype=torch.float32)
        else:
            item["label_mask"] = None
        if self.X_static is not None:
            item["static"] = torch.tensor(self.X_static[idx], dtype=torch.float32)
        else:
            item["static"] = None
        if self.times is not None:
            item["times"] = torch.tensor(self.times[idx], dtype=torch.float32)
        else:
            item["times"] = None
        if self.X_note is not None:
            item["note_seq"] = torch.tensor(self.X_note[idx], dtype=torch.float32)
        else:
            item["note_seq"] = None
        return item


def sequence_collate(batch):
    seq = torch.stack([b["seq"] for b in batch], dim=0)
    lengths = torch.stack([b["length"] for b in batch], dim=0)
    labels = torch.stack([b["label"] for b in batch], dim=0)
    mask_list = [b.get("label_mask") for b in batch]
    if mask_list[0] is None:
        label_mask = None
    else:
        label_mask = torch.stack(mask_list, dim=0)
    static_list = [b["static"] for b in batch]
    if static_list[0] is None:
        static = None
    else:
        static = torch.stack(static_list, dim=0)

    times_list = [b["times"] for b in batch]
    if times_list[0] is None:
        times = None
    else:
        times = torch.stack(times_list, dim=0)

    note_list = [b.get("note_seq") for b in batch]
    if note_list[0] is None:
        note_seq = None
    else:
        note_seq = torch.stack(note_list, dim=0)

    idxs = torch.tensor([b["idx"] for b in batch], dtype=torch.long)
    return {
        "seq": seq,
        "lengths": lengths,
        "static": static,
        "times": times,
        "note_seq": note_seq,
        "label": labels,
        "label_mask": label_mask,
        "idxs": idxs,
    }
