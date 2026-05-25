import json
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class TokenizedSequenceSet:
    input_ids: np.ndarray
    attention_mask: np.ndarray
    prefix_ids: np.ndarray
    prefix_mask: np.ndarray
    labels: np.ndarray


class EthosSequenceTokenizer:
    """
    ETHOS-like tokenizer for sequence benchmarks:
    - numeric values -> feature token + quantile token
    - irregular intervals -> separator tokens
    - outcome token is appended and predicted autoregressively
    """

    SEP_NAMES = [
        "_5m-15m",
        "_15m-1h",
        "_1h-2h",
        "_2h-6h",
        "_6h-12h",
        "_12h-1d",
        "_1d-3d",
        "_3d-1w",
        "_1w-2w",
        "_2w-1mt",
        "_1mt-3mt",
        "_3mt-6mt",
        "_=6mt",
    ]
    SEP_BINS_DAYS = np.array(
        [
            5 / (60 * 24),
            15 / (60 * 24),
            1 / 24,
            2 / 24,
            6 / 24,
            12 / 24,
            1,
            3,
            7,
            14,
            30,
            90,
            180,
        ],
        dtype=np.float32,
    )

    def __init__(
        self,
        n_quantiles: int = 10,
        max_seq_len: int = 512,
        dynamic_top_k: int = 12,
        static_top_k: int = 8,
        time_feature_index: Optional[int] = None,
        include_time_tokens: bool = True,
        num_classes: int = 3,
    ):
        self.n_quantiles = int(n_quantiles)
        self.max_seq_len = int(max_seq_len)
        self.dynamic_top_k = int(dynamic_top_k)
        self.static_top_k = int(static_top_k)
        self.time_feature_index = time_feature_index
        self.include_time_tokens = bool(include_time_tokens)
        self.num_classes = int(num_classes)

        self.dynamic_indices: list[int] = []
        self.static_indices: list[int] = []
        self.dynamic_bins: dict[int, np.ndarray] = {}
        self.static_bins: dict[int, np.ndarray] = {}

        self.stoi: dict[str, int] = {}
        self.itos: dict[int, str] = {}
        self.label_token_ids: list[int] = []

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    @property
    def pad_id(self) -> int:
        return self.stoi["<pad>"]

    def fit(
        self,
        X_seq: np.ndarray,
        lengths: np.ndarray,
        X_static: Optional[np.ndarray] = None,
        times: Optional[np.ndarray] = None,
    ) -> None:
        self.dynamic_indices = self._select_dynamic_features(X_seq, lengths)
        self.static_indices = self._select_static_features(X_static)

        self.dynamic_bins = {
            feat_idx: self._fit_bins(self._collect_feature_values(X_seq, lengths, feat_idx))
            for feat_idx in self.dynamic_indices
        }
        self.static_bins = {}
        if X_static is not None and len(self.static_indices):
            for feat_idx in self.static_indices:
                self.static_bins[feat_idx] = self._fit_bins(X_static[:, feat_idx])

        self._build_vocab()

    def transform(
        self,
        X_seq: np.ndarray,
        lengths: np.ndarray,
        y: np.ndarray,
        X_static: Optional[np.ndarray] = None,
        times: Optional[np.ndarray] = None,
    ) -> TokenizedSequenceSet:
        n = X_seq.shape[0]
        input_ids = np.full((n, self.max_seq_len), self.pad_id, dtype=np.int64)
        attention_mask = np.zeros((n, self.max_seq_len), dtype=np.int64)
        prefix_ids = np.full((n, self.max_seq_len), self.pad_id, dtype=np.int64)
        prefix_mask = np.zeros((n, self.max_seq_len), dtype=np.int64)
        labels = y.astype(np.int64)

        for i in range(n):
            seq = X_seq[i]
            length = int(lengths[i])
            static = None if X_static is None else X_static[i]
            time_row = None if times is None else times[i]
            full_tokens = self._encode_sample(
                seq=seq,
                length=length,
                label=int(labels[i]),
                x_static=static,
                times=time_row,
                include_label=True,
            )
            prefix_tokens = self._encode_sample(
                seq=seq,
                length=length,
                label=None,
                x_static=static,
                times=time_row,
                include_label=False,
                include_eos=False,
            )

            full_ids, full_mask = self._tokens_to_ids(full_tokens)
            p_ids, p_mask = self._tokens_to_ids(prefix_tokens)

            input_ids[i] = full_ids
            attention_mask[i] = full_mask
            prefix_ids[i] = p_ids
            prefix_mask[i] = p_mask

        return TokenizedSequenceSet(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prefix_ids=prefix_ids,
            prefix_mask=prefix_mask,
            labels=labels,
        )

    def dump_metadata(self, path: str) -> None:
        payload = {
            "n_quantiles": self.n_quantiles,
            "max_seq_len": self.max_seq_len,
            "dynamic_top_k": self.dynamic_top_k,
            "static_top_k": self.static_top_k,
            "time_feature_index": self.time_feature_index,
            "num_classes": self.num_classes,
            "dynamic_indices": self.dynamic_indices,
            "static_indices": self.static_indices,
            "vocab_size": self.vocab_size,
            "label_token_ids": self.label_token_ids,
            "stoi": self.stoi,
            "dynamic_bins": {str(k): v.tolist() for k, v in self.dynamic_bins.items()},
            "static_bins": {str(k): v.tolist() for k, v in self.static_bins.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def _select_dynamic_features(self, X_seq: np.ndarray, lengths: np.ndarray) -> list[int]:
        n_features = X_seq.shape[2]
        valid_values = [[] for _ in range(n_features)]
        for i, L in enumerate(lengths):
            if L <= 0:
                continue
            chunk = X_seq[i, : int(L), :]
            for f in range(n_features):
                vals = chunk[:, f]
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    valid_values[f].append(vals)

        variances = np.full(n_features, -1.0, dtype=np.float64)
        for f in range(n_features):
            if self.time_feature_index is not None and f == self.time_feature_index:
                continue
            if not valid_values[f]:
                continue
            vals = np.concatenate(valid_values[f], axis=0)
            variances[f] = float(np.var(vals))

        ranked = np.argsort(-variances)
        selected = [int(idx) for idx in ranked if variances[idx] >= 0][: self.dynamic_top_k]
        return selected

    def _select_static_features(self, X_static: Optional[np.ndarray]) -> list[int]:
        if X_static is None or X_static.size == 0:
            return []
        variances = np.var(X_static, axis=0)
        ranked = np.argsort(-variances)
        return [int(idx) for idx in ranked[: self.static_top_k]]

    def _collect_feature_values(
        self, X_seq: np.ndarray, lengths: np.ndarray, feature_idx: int
    ) -> np.ndarray:
        parts = []
        for i, L in enumerate(lengths):
            if L <= 0:
                continue
            vals = X_seq[i, : int(L), feature_idx]
            vals = vals[np.isfinite(vals)]
            if vals.size:
                parts.append(vals)
        if not parts:
            return np.array([0.0], dtype=np.float32)
        return np.concatenate(parts, axis=0).astype(np.float32)

    def _fit_bins(self, values: np.ndarray) -> np.ndarray:
        values = values[np.isfinite(values)]
        if values.size == 0:
            return np.array([0.0, 1.0], dtype=np.float32)
        qs = np.linspace(0, 1, self.n_quantiles + 1)
        bins = np.quantile(values, qs).astype(np.float32)
        bins = np.unique(bins)
        if bins.size < 2:
            v = float(values[0])
            bins = np.array([v - 1e-6, v + 1e-6], dtype=np.float32)
        return bins

    def _build_vocab(self) -> None:
        tokens = ["<pad>", "<bos>", "<eos>"]
        tokens.extend([f"Q{i}" for i in range(1, self.n_quantiles + 1)])
        tokens.extend(self.SEP_NAMES)
        tokens.extend([f"DYN_{idx}" for idx in self.dynamic_indices])
        tokens.extend([f"STA_{idx}" for idx in self.static_indices])
        tokens.extend([f"LABEL_{i}" for i in range(self.num_classes)])

        self.stoi = {t: i for i, t in enumerate(tokens)}
        self.itos = {i: t for t, i in self.stoi.items()}
        self.label_token_ids = [self.stoi[f"LABEL_{i}"] for i in range(self.num_classes)]

    def _value_to_qtoken(self, value: float, bins: np.ndarray) -> str:
        value = float(np.clip(value, bins[0], bins[-1]))
        q_idx = int(np.searchsorted(bins, value, side="right") - 1)
        q_idx = int(np.clip(q_idx, 0, self.n_quantiles - 1))
        return f"Q{q_idx + 1}"

    def _time_tokens(self, delta_days: float) -> list[str]:
        if delta_days < self.SEP_BINS_DAYS[0]:
            return []
        if delta_days <= self.SEP_BINS_DAYS[-1]:
            sep_idx = int(np.searchsorted(self.SEP_BINS_DAYS, delta_days, side="right") - 1)
            sep_idx = int(np.clip(sep_idx, 0, len(self.SEP_NAMES) - 1))
            return [self.SEP_NAMES[sep_idx]]
        n_long = int(round(delta_days / float(self.SEP_BINS_DAYS[-1])))
        return [self.SEP_NAMES[-1]] * max(1, n_long)

    def _encode_static(self, x_static: Optional[np.ndarray]) -> list[str]:
        if x_static is None:
            return []
        tokens = []
        for idx in self.static_indices:
            value = x_static[idx]
            if not np.isfinite(value):
                continue
            tokens.append(f"STA_{idx}")
            tokens.append(self._value_to_qtoken(value, self.static_bins[idx]))
        return tokens

    def _encode_visits(
        self, seq: np.ndarray, length: int, times: Optional[np.ndarray] = None
    ) -> list[str]:
        tokens = []
        for t in range(max(0, int(length))):
            if self.include_time_tokens and t > 0 and times is not None:
                delta = float(times[t] - times[t - 1])
                if np.isfinite(delta) and delta > 0:
                    tokens.extend(self._time_tokens(delta))
            visit = seq[t]
            for feat_idx in self.dynamic_indices:
                value = visit[feat_idx]
                if not np.isfinite(value):
                    continue
                tokens.append(f"DYN_{feat_idx}")
                tokens.append(self._value_to_qtoken(value, self.dynamic_bins[feat_idx]))
        return tokens

    def _encode_sample(
        self,
        seq: np.ndarray,
        length: int,
        label: Optional[int],
        x_static: Optional[np.ndarray],
        times: Optional[np.ndarray],
        include_label: bool,
        include_eos: bool = True,
    ) -> list[str]:
        static_tokens = self._encode_static(x_static)
        body_tokens = self._encode_visits(seq, length, times)

        reserve = 1 if include_label else 0
        if include_eos:
            reserve += 1

        start = ["<bos>", *static_tokens]
        keep_body = max(0, self.max_seq_len - len(start) - reserve)
        if len(body_tokens) > keep_body:
            body_tokens = body_tokens[-keep_body:]

        out = [*start, *body_tokens]
        if include_label:
            out.append(f"LABEL_{int(label)}")
        if include_eos:
            out.append("<eos>")
        return out

    def _tokens_to_ids(self, tokens: list[str]) -> tuple[np.ndarray, np.ndarray]:
        ids = np.full(self.max_seq_len, self.pad_id, dtype=np.int64)
        mask = np.zeros(self.max_seq_len, dtype=np.int64)
        n = min(len(tokens), self.max_seq_len)
        ids[:n] = [self.stoi[t] for t in tokens[:n]]
        mask[:n] = 1
        return ids, mask
