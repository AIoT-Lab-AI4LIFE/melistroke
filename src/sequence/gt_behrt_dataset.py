from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


GTBEHRT_VST_TOKEN = "<VST>"
GTBEHRT_PAD_TOKEN = "<PAD>"

NODE_TYPE_PAD = 0
NODE_TYPE_VST = 1
NODE_TYPE_ICD = 2
NODE_TYPE_LAB = 3
NODE_TYPE_OMR = 4


@dataclass
class _ValueFeature:
    feature_name: str
    value_index: int
    mask_index: int | None
    token_prefix: str
    node_type: int


@dataclass
class GTBEHRTVisitTokenizer:
    """Fit and apply GT-BEHRT visit-graph tokens on the v2.1 structured tensor.

    The original GT-BEHRT code builds one graph per visit from medical-code nodes
    plus a virtual visit node. For our fair structured benchmark, ICD features are
    used directly as code nodes and continuous labs/OMR vitals are converted to
    train-fitted quantile-bin code nodes.
    """

    feature_names: list[str]
    static_feature_names: list[str] | None = None
    max_nodes_per_visit: int = 32
    num_value_bins: int = 10
    include_icd: bool = True
    include_lab_bins: bool = True
    include_omr_bins: bool = True
    min_values_for_bins: int = 8
    vocab: dict[str, int] = field(default_factory=dict)
    token_node_types: dict[str, int] = field(default_factory=dict)
    value_bin_edges: dict[str, list[float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.feature_names = [str(name) for name in self.feature_names]
        self.static_feature_names = [str(name) for name in (self.static_feature_names or [])]
        self.max_nodes_per_visit = int(self.max_nodes_per_visit)
        self.num_value_bins = int(self.num_value_bins)
        if self.max_nodes_per_visit < 2:
            raise ValueError("GT-BEHRT requires max_nodes_per_visit >= 2.")
        if not self.vocab:
            self.vocab = {GTBEHRT_VST_TOKEN: 0, GTBEHRT_PAD_TOKEN: 1}
            self.token_node_types = {
                GTBEHRT_VST_TOKEN: NODE_TYPE_VST,
                GTBEHRT_PAD_TOKEN: NODE_TYPE_PAD,
            }
        self._feature_index = {name: i for i, name in enumerate(self.feature_names)}
        self._icd_features = self._resolve_icd_features()
        self._value_features = self._resolve_value_features()

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_token_id(self) -> int:
        return self.vocab[GTBEHRT_PAD_TOKEN]

    @property
    def vst_token_id(self) -> int:
        return self.vocab[GTBEHRT_VST_TOKEN]

    def fit(self, X_seq: np.ndarray, lengths: np.ndarray) -> "GTBEHRTVisitTokenizer":
        X = np.asarray(X_seq)
        L = np.asarray(lengths, dtype=np.int64)
        if X.ndim != 3:
            raise ValueError(f"Expected X_seq with shape [N,T,F], got {X.shape}.")
        if X.shape[2] != len(self.feature_names):
            raise ValueError(
                f"Feature metadata length {len(self.feature_names)} does not match X_seq dim {X.shape[2]}."
            )

        if self.include_icd:
            for token, _ in self._icd_features:
                self._add_token(token, NODE_TYPE_ICD)

        for item in self._value_features:
            values = self._collect_values(X, L, item)
            if values.size == 0:
                continue
            edges = self._fit_edges(values)
            self.value_bin_edges[item.feature_name] = [float(v) for v in edges.tolist()]
            for bin_idx in range(len(edges) + 1):
                self._add_token(f"{item.token_prefix}::bin_{bin_idx}", item.node_type)
        return self

    def encode_sequence(
        self,
        seq: np.ndarray,
        length: int,
        static: np.ndarray | None = None,
        times_days: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        seq = np.asarray(seq)
        max_visits = int(seq.shape[0])
        node_ids = np.full(
            (max_visits, self.max_nodes_per_visit),
            self.pad_token_id,
            dtype=np.int64,
        )
        node_type_ids = np.zeros_like(node_ids, dtype=np.int64)
        node_mask = np.zeros_like(node_ids, dtype=np.bool_)
        visit_mask = np.zeros((max_visits,), dtype=np.bool_)
        age_ids = np.zeros((max_visits,), dtype=np.int64)
        time_ids = np.zeros((max_visits,), dtype=np.int64)
        type_ids = np.zeros((max_visits,), dtype=np.int64)
        pos_ids = np.arange(max_visits, dtype=np.int64)

        static = None if static is None else np.asarray(static, dtype=np.float32)
        age_id = self._age_id(static)
        usable_len = min(max(int(length), 0), max_visits)
        for t in range(max_visits):
            node_ids[t, 0] = self.vst_token_id
            node_type_ids[t, 0] = NODE_TYPE_VST
            node_mask[t, 0] = True
            age_ids[t] = age_id
            pos_ids[t] = min(t, max_visits - 1)
            if t >= usable_len:
                continue
            visit_mask[t] = True
            type_ids[t] = 1
            if times_days is not None and t < len(times_days):
                time_ids[t] = self._clip_id(times_days[t], upper=366)
            tokens = self._visit_tokens(seq[t])
            for dst, (token_id, node_type) in enumerate(tokens[: self.max_nodes_per_visit - 1], start=1):
                node_ids[t, dst] = token_id
                node_type_ids[t, dst] = node_type
                node_mask[t, dst] = True

        return {
            "node_ids": node_ids,
            "node_type_ids": node_type_ids,
            "node_mask": node_mask,
            "visit_mask": visit_mask,
            "age_ids": age_ids,
            "time_ids": time_ids,
            "type_ids": type_ids,
            "pos_ids": pos_ids,
        }

    def dump_metadata(self, path: str | Path) -> None:
        payload = asdict(self)
        payload["vocab_size"] = self.vocab_size
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("w") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)

    def _resolve_icd_features(self) -> list[tuple[str, int]]:
        if not self.include_icd:
            return []
        out = []
        for idx, name in enumerate(self.feature_names):
            if name.startswith("icd::"):
                out.append((name, idx))
        return out

    def _resolve_value_features(self) -> list[_ValueFeature]:
        out: list[_ValueFeature] = []
        if self.include_lab_bins:
            out.extend(
                self._resolve_group_features(
                    value_prefix="lab::",
                    mask_prefix="lab_mask::",
                    token_group="lab",
                    node_type=NODE_TYPE_LAB,
                )
            )
        if self.include_omr_bins:
            out.extend(
                self._resolve_group_features(
                    value_prefix="omr::",
                    mask_prefix="omr_mask::",
                    token_group="omr",
                    node_type=NODE_TYPE_OMR,
                )
            )
        return out

    def _resolve_group_features(
        self,
        value_prefix: str,
        mask_prefix: str,
        token_group: str,
        node_type: int,
    ) -> list[_ValueFeature]:
        out = []
        for value_name, value_idx in self._feature_index.items():
            if not value_name.startswith(value_prefix):
                continue
            short_name = value_name.removeprefix(value_prefix)
            mask_idx = self._feature_index.get(f"{mask_prefix}{short_name}")
            out.append(
                _ValueFeature(
                    feature_name=value_name,
                    value_index=value_idx,
                    mask_index=mask_idx,
                    token_prefix=f"{token_group}::{short_name}",
                    node_type=node_type,
                )
            )
        return out

    def _collect_values(self, X: np.ndarray, lengths: np.ndarray, item: _ValueFeature) -> np.ndarray:
        values = []
        for row_idx, length in enumerate(lengths.astype(np.int64).tolist()):
            if length <= 0:
                continue
            visit_values = X[row_idx, : int(length), item.value_index]
            if item.mask_index is not None:
                valid = X[row_idx, : int(length), item.mask_index] > 0.5
            else:
                valid = np.isfinite(visit_values) & (np.abs(visit_values) > 1e-12)
            if valid.any():
                values.append(visit_values[valid])
        if not values:
            return np.zeros((0,), dtype=np.float32)
        return np.concatenate(values).astype(np.float32)

    def _fit_edges(self, values: np.ndarray) -> np.ndarray:
        values = values[np.isfinite(values)]
        if values.size < max(2, int(self.min_values_for_bins)):
            return np.asarray([], dtype=np.float32)
        quantiles = np.linspace(0.0, 1.0, int(self.num_value_bins) + 1)[1:-1]
        edges = np.quantile(values, quantiles).astype(np.float32)
        return np.unique(edges)

    def _visit_tokens(self, visit: np.ndarray) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        if self.include_icd:
            for token, idx in self._icd_features:
                if float(visit[idx]) > 0.5:
                    out.append((self.vocab[token], NODE_TYPE_ICD))
        for item in self._value_features:
            edges = self.value_bin_edges.get(item.feature_name)
            if edges is None:
                continue
            value = float(visit[item.value_index])
            if not np.isfinite(value):
                continue
            if item.mask_index is not None and float(visit[item.mask_index]) <= 0.5:
                continue
            if item.mask_index is None and abs(value) <= 1e-12:
                continue
            bin_idx = int(np.digitize(value, np.asarray(edges, dtype=np.float32), right=False))
            token = f"{item.token_prefix}::bin_{bin_idx}"
            token_id = self.vocab.get(token)
            if token_id is not None:
                out.append((token_id, item.node_type))
        return out

    def _add_token(self, token: str, node_type: int) -> None:
        if token in self.vocab:
            return
        self.vocab[token] = len(self.vocab)
        self.token_node_types[token] = int(node_type)

    def _age_id(self, static: np.ndarray | None) -> int:
        if static is None or "age_norm" not in self.static_feature_names:
            return 0
        idx = self.static_feature_names.index("age_norm")
        if idx >= len(static):
            return 0
        return self._clip_id(float(static[idx]) * 100.0, upper=102)

    @staticmethod
    def _clip_id(value: float, upper: int) -> int:
        if not np.isfinite(value):
            return 0
        return int(np.clip(round(float(value)), 0, int(upper)))


class GTBEHRTDataset(Dataset):
    def __init__(
        self,
        X_seq: np.ndarray,
        lengths: np.ndarray,
        labels: np.ndarray,
        label_mask: np.ndarray,
        tokenizer: GTBEHRTVisitTokenizer,
        X_static: np.ndarray | None = None,
        times_days: np.ndarray | None = None,
        meta_idx: np.ndarray | None = None,
    ):
        self.X_seq = np.asarray(X_seq, dtype=np.float32)
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.label_mask = np.asarray(label_mask, dtype=np.float32)
        self.X_static = None if X_static is None else np.asarray(X_static, dtype=np.float32)
        self.times_days = None if times_days is None else np.asarray(times_days, dtype=np.float32)
        self.meta_idx = np.arange(len(self.labels), dtype=np.int64) if meta_idx is None else np.asarray(meta_idx, dtype=np.int64)
        self.tokenizer = tokenizer

    @property
    def y(self) -> np.ndarray:
        return self.labels

    @property
    def y_mask(self) -> np.ndarray:
        return self.label_mask

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        static = None if self.X_static is None else self.X_static[idx]
        times = None if self.times_days is None else self.times_days[idx]
        encoded = self.tokenizer.encode_sequence(
            self.X_seq[idx],
            int(self.lengths[idx]),
            static=static,
            times_days=times,
        )
        item = {
            key: torch.as_tensor(value, dtype=torch.bool if key.endswith("mask") else torch.long)
            for key, value in encoded.items()
        }
        item["label"] = torch.as_tensor(self.labels[idx], dtype=torch.float32)
        item["label_mask"] = torch.as_tensor(self.label_mask[idx], dtype=torch.float32)
        item["idx"] = int(self.meta_idx[idx])
        return item


def gt_behrt_collate(batch: list[dict]) -> dict:
    keys = ["node_ids", "node_type_ids", "node_mask", "visit_mask", "age_ids", "time_ids", "type_ids", "pos_ids"]
    out = {key: torch.stack([item[key] for item in batch], dim=0) for key in keys}
    out["label"] = torch.stack([item["label"] for item in batch], dim=0)
    out["label_mask"] = torch.stack([item["label_mask"] for item in batch], dim=0)
    out["idxs"] = torch.as_tensor([int(item["idx"]) for item in batch], dtype=torch.long)
    return out
