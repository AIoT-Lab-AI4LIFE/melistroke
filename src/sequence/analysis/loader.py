from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class PredictionRepository:
    REQUIRED_COLUMNS = [
        "idx",
        "y_true",
        "y_pred",
    ]
    META_COLUMNS = [
        "subject_id",
        "hadm_id",
        "admittime",
        "stroke_label",
    ]
    FOLD_PATTERN = re.compile(r"preds_fold_(\d+)\.csv$")

    def __init__(self, results_root: str | Path, experiments: list[str]):
        self.results_root = Path(results_root)
        self.experiments = list(experiments)

    def load_all(self) -> dict[str, pd.DataFrame]:
        frames: dict[str, pd.DataFrame] = {}
        for exp_name in self.experiments:
            frames[exp_name] = self._load_single_experiment(exp_name)
        return frames

    def _load_single_experiment(self, exp_name: str) -> pd.DataFrame:
        pred_dir = self.results_root / exp_name / "predictions"
        if not pred_dir.exists():
            raise FileNotFoundError(f"Prediction directory not found: {pred_dir}")

        files = sorted(pred_dir.glob("preds_fold_*.csv"), key=self._fold_sort_key)
        if not files:
            raise FileNotFoundError(f"No preds_fold_*.csv found in: {pred_dir}")

        fold_frames: list[pd.DataFrame] = []
        for path in files:
            fold = self._parse_fold_id(path)
            df = pd.read_csv(path)
            self._validate_columns(df, path)
            df = self._normalize_types(df)
            df["fold"] = fold
            fold_frames.append(df)

        merged = pd.concat(fold_frames, axis=0, ignore_index=True)
        merged = self._derive_common_fields(merged, exp_name)
        merged.sort_values(["idx", "fold"], inplace=True)
        merged.reset_index(drop=True, inplace=True)
        return merged

    @classmethod
    def _validate_columns(cls, df: pd.DataFrame, path: Path) -> None:
        missing = [c for c in cls.REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns {missing} in file: {path}")
        prob_cols = cls._probability_columns(df)
        if not prob_cols:
            raise ValueError(f"Missing probability columns prob_* in file: {path}")

    @staticmethod
    def _normalize_types(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["idx"] = out["idx"].astype(np.int64)
        out["y_true"] = out["y_true"].astype(np.int64)
        out["y_pred"] = out["y_pred"].astype(np.int64)
        for c in PredictionRepository._probability_columns(out):
            out[c] = out[c].astype(np.float32)
        if "admittime" in out.columns:
            out["admittime"] = pd.to_datetime(out["admittime"], errors="coerce")
        return out

    @staticmethod
    def _derive_common_fields(df: pd.DataFrame, exp_name: str) -> pd.DataFrame:
        out = df.copy()
        prob_cols = PredictionRepository._probability_columns(out)
        probs = out[prob_cols].to_numpy(dtype=np.float32)
        probs_sorted = np.sort(probs, axis=1)

        out["experiment"] = exp_name
        out["correct"] = (out["y_true"] == out["y_pred"]).astype(np.int64)
        out["confidence"] = probs_sorted[:, -1]
        out["margin"] = probs_sorted[:, -1] - probs_sorted[:, -2]
        out["error_pair"] = out["y_true"].astype(str) + "->" + out["y_pred"].astype(str)
        out["is_high_conf"] = (out["confidence"] >= 0.8).astype(np.int64)
        out["error_type"] = np.where(
            out["correct"] == 1,
            "correct",
            np.where(out["is_high_conf"] == 1, "wrong_high_conf", "wrong_low_conf"),
        )
        return out

    @staticmethod
    def _probability_columns(df: pd.DataFrame) -> list[str]:
        cols = []
        for col in df.columns:
            match = re.fullmatch(r"prob_(\d+)", str(col))
            if match:
                cols.append((int(match.group(1)), col))
        cols.sort(key=lambda item: item[0])
        return [col for _, col in cols]

    @classmethod
    def _parse_fold_id(cls, path: Path) -> int:
        match = cls.FOLD_PATTERN.search(path.name)
        if not match:
            raise ValueError(f"Cannot parse fold id from file name: {path.name}")
        return int(match.group(1))

    @classmethod
    def _fold_sort_key(cls, path: Path) -> int:
        return cls._parse_fold_id(path)

    @classmethod
    def common_columns(cls, df: pd.DataFrame) -> list[str]:
        cols = list(cls.REQUIRED_COLUMNS) + cls.META_COLUMNS + ["fold"]
        return [c for c in cols if c in df.columns]


class SequenceFeatureStore:
    def __init__(self, sequence_npz_path: str | Path | None):
        self.sequence_npz_path = None if sequence_npz_path is None else Path(sequence_npz_path)
        self._cached_npz: dict[str, Any] | None = None

    @property
    def available(self) -> bool:
        return self.sequence_npz_path is not None and self.sequence_npz_path.exists()

    def load_history_lengths(self) -> pd.DataFrame:
        npz = self._load_npz()
        lengths = np.asarray(npz["lengths"]).astype(np.int64)
        return pd.DataFrame({"idx": np.arange(len(lengths), dtype=np.int64), "history_length": lengths})

    def build_pca_features(self) -> pd.DataFrame:
        """
        Build compact sample-level features from sequence tensors for global PCA:
        - dynamic mean/std/last over valid history window
        - static features (if available)
        """
        npz = self._load_npz()
        x_seq = np.asarray(npz["X_seq"]).astype(np.float32)
        lengths = np.asarray(npz["lengths"]).astype(np.int64)
        x_static = np.asarray(npz["X_static"]).astype(np.float32) if "X_static" in npz else None

        n_samples, _, dyn_dim = x_seq.shape
        seq_mean = np.zeros((n_samples, dyn_dim), dtype=np.float32)
        seq_std = np.zeros((n_samples, dyn_dim), dtype=np.float32)
        seq_last = np.zeros((n_samples, dyn_dim), dtype=np.float32)

        for i in range(n_samples):
            l = int(lengths[i])
            l = max(l, 1)
            chunk = x_seq[i, :l, :]
            seq_mean[i] = chunk.mean(axis=0)
            seq_std[i] = chunk.std(axis=0)
            seq_last[i] = chunk[l - 1]

        parts = [seq_mean, seq_std, seq_last]
        if x_static is not None:
            parts.append(x_static)
        dense = np.concatenate(parts, axis=1)

        cols = [f"f_{i}" for i in range(dense.shape[1])]
        feat_df = pd.DataFrame(dense, columns=cols)
        feat_df.insert(0, "idx", np.arange(n_samples, dtype=np.int64))
        return feat_df

    def _load_npz(self) -> dict[str, Any]:
        if not self.available:
            raise FileNotFoundError(
                f"sequence_npz not found: {self.sequence_npz_path}. "
                "Provide --sequence-npz to enable length/PCA analysis."
            )
        if self._cached_npz is None:
            loaded = np.load(self.sequence_npz_path, allow_pickle=True)
            self._cached_npz = {k: loaded[k] for k in loaded.files}
        return self._cached_npz
