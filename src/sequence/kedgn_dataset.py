from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


LAB_DESCRIPTIONS = {
    "glucose": "Blood glucose concentration, a marker of diabetes, stress response, and vascular risk.",
    "hba1c": "Hemoglobin A1c, a long-term marker of glycemic control and diabetes burden.",
    "creatinine": "Serum creatinine, a marker of kidney function and renal vascular risk.",
    "blood_urea_nitrogen": "Blood urea nitrogen, a marker of renal function, perfusion, and dehydration.",
    "total_cholesterol": "Total cholesterol concentration, a lipid risk factor for atherosclerotic disease.",
    "ldl_c": "Low-density lipoprotein cholesterol, an atherogenic lipid marker.",
    "hdl_c": "High-density lipoprotein cholesterol, a protective lipid marker.",
    "triglycerides": "Serum triglycerides, a metabolic and lipid risk marker.",
    "pt": "Prothrombin time, a coagulation test reflecting extrinsic clotting pathway activity.",
    "inr": "International normalized ratio, a standardized coagulation measure related to anticoagulation.",
    "aptt": "Activated partial thromboplastin time, a coagulation test for intrinsic pathway activity.",
    "hemoglobin": "Hemoglobin concentration, reflecting anemia, oxygen carrying capacity, and bleeding risk.",
    "platelet_count": "Platelet count, a hematologic marker related to thrombosis and bleeding risk.",
    "white_blood_cells": "White blood cell count, a marker of inflammation, infection, and physiologic stress.",
    "c_reactive_protein": "C-reactive protein, an inflammatory biomarker related to vascular risk.",
}

OMR_DESCRIPTIONS = {
    "systolic_bp": "Systolic blood pressure, a major clinical risk factor for ischemic and hemorrhagic stroke.",
    "diastolic_bp": "Diastolic blood pressure, a cardiovascular vital sign related to vascular risk.",
    "bmi": "Body mass index, a marker of obesity and metabolic risk.",
    "weight": "Body weight, a longitudinal anthropometric measurement.",
    "height": "Body height, an anthropometric measurement used with weight and body mass index.",
    "egfr": "Estimated glomerular filtration rate, a marker of chronic kidney function.",
}


@dataclass
class KEDGNVariableSpec:
    name: str
    kind: str
    value_index: int
    mask_index: int | None
    normalize: bool
    mean: float = 0.0
    std: float = 1.0
    description: str = ""


class KEDGNFeatureAdapter:
    """Map the v2.1 structured visit tensor into KEDGN variables.

    ICD diagnosis slots are treated as observed binary state variables at every
    real visit. Continuous lab/OMR variables use their explicit observation
    masks, preserving KEDGN's no-imputation behavior for genuinely missing
    measurements.
    """

    def __init__(
        self,
        feature_names: list[str],
        *,
        patients_jsonl: str | Path | None = None,
        include_icd: bool = True,
        include_labs: bool = True,
        include_omr: bool = True,
        normalize_continuous: bool = True,
        time_scale: float = 365.0,
    ):
        self.feature_names = [str(name) for name in feature_names]
        self.feature_index = {name: i for i, name in enumerate(self.feature_names)}
        self.patients_jsonl = None if patients_jsonl is None else Path(patients_jsonl)
        self.include_icd = bool(include_icd)
        self.include_labs = bool(include_labs)
        self.include_omr = bool(include_omr)
        self.normalize_continuous = bool(normalize_continuous)
        self.time_scale = float(time_scale) if float(time_scale) > 0 else 1.0
        self.specs = self._build_specs()

    @property
    def num_variables(self) -> int:
        return len(self.specs)

    def fit(self, X_seq: np.ndarray, lengths: np.ndarray) -> "KEDGNFeatureAdapter":
        X = np.asarray(X_seq, dtype=np.float32)
        L = np.asarray(lengths, dtype=np.int64)
        if X.ndim != 3:
            raise ValueError(f"Expected X_seq with shape [N,T,F], got {X.shape}.")
        if X.shape[2] != len(self.feature_names):
            raise ValueError(
                f"feature_names length {len(self.feature_names)} does not match X_seq dim {X.shape[2]}."
            )

        descriptions = self._build_descriptions()
        for spec in self.specs:
            spec.description = descriptions.get(spec.name, _fallback_description(spec.name, spec.kind))
            if not spec.normalize:
                spec.mean = 0.0
                spec.std = 1.0
                continue

            values: list[np.ndarray] = []
            for row_idx, length in enumerate(L.tolist()):
                usable_len = max(0, min(int(length), X.shape[1]))
                if usable_len <= 0:
                    continue
                raw = X[row_idx, :usable_len, spec.value_index]
                mask = self._continuous_mask(X[row_idx, :usable_len], spec)
                if mask.any():
                    values.append(raw[mask])
            if values:
                all_values = np.concatenate(values).astype(np.float32)
                mean = float(np.mean(all_values))
                std = float(np.std(all_values))
                spec.mean = mean
                spec.std = std if std >= 1e-6 else 1.0
            else:
                spec.mean = 0.0
                spec.std = 1.0
        return self

    def transform_sequence(
        self,
        seq: np.ndarray,
        length: int,
        *,
        times_days: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        seq = np.asarray(seq, dtype=np.float32)
        max_visits = int(seq.shape[0])
        usable_len = max(0, min(int(length), max_visits))
        values = np.zeros((max_visits, self.num_variables), dtype=np.float32)
        observed = np.zeros_like(values, dtype=np.float32)

        for var_idx, spec in enumerate(self.specs):
            raw = seq[:, spec.value_index].astype(np.float32, copy=False)
            if spec.kind == "icd":
                if usable_len > 0:
                    values[:usable_len, var_idx] = raw[:usable_len]
                    observed[:usable_len, var_idx] = 1.0
                continue

            if usable_len <= 0:
                continue
            mask = self._continuous_mask(seq[:usable_len], spec)
            if mask.any():
                normalized = (raw[:usable_len] - float(spec.mean)) / float(spec.std)
                values[:usable_len, var_idx] = normalized * mask.astype(np.float32)
                observed[:usable_len, var_idx] = mask.astype(np.float32)

        time_vector = self._time_vector(seq, usable_len, times_days)
        times = np.repeat(time_vector[:, None], self.num_variables, axis=1).astype(np.float32)
        avg_interval = self._avg_interval(time_vector, observed, usable_len)
        return {
            "values": values,
            "observed_mask": observed,
            "times": times,
            "avg_interval": avg_interval,
        }

    def variable_metadata(self) -> list[dict[str, Any]]:
        return [asdict(spec) for spec in self.specs]

    def dump_metadata(self, path: str | Path) -> None:
        payload = {
            "feature_names": self.feature_names,
            "include_icd": self.include_icd,
            "include_labs": self.include_labs,
            "include_omr": self.include_omr,
            "normalize_continuous": self.normalize_continuous,
            "time_scale": self.time_scale,
            "num_variables": self.num_variables,
            "variables": self.variable_metadata(),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)

    def _build_specs(self) -> list[KEDGNVariableSpec]:
        specs: list[KEDGNVariableSpec] = []
        if self.include_icd:
            for idx, name in enumerate(self.feature_names):
                if name.startswith("icd::"):
                    specs.append(
                        KEDGNVariableSpec(
                            name=name,
                            kind="icd",
                            value_index=idx,
                            mask_index=None,
                            normalize=False,
                        )
                    )

        if self.include_labs:
            specs.extend(self._continuous_specs("lab::", "lab_mask::", kind="lab"))
        if self.include_omr:
            specs.extend(self._continuous_specs("omr::", "omr_mask::", kind="omr"))

        if not specs:
            raise ValueError("KEDGN requires at least one variable. Enable ICD, labs, or OMR variables.")
        return specs

    def _continuous_specs(self, value_prefix: str, mask_prefix: str, *, kind: str) -> list[KEDGNVariableSpec]:
        out: list[KEDGNVariableSpec] = []
        for value_name, value_idx in self.feature_index.items():
            if not value_name.startswith(value_prefix):
                continue
            short_name = value_name.removeprefix(value_prefix)
            out.append(
                KEDGNVariableSpec(
                    name=value_name,
                    kind=kind,
                    value_index=int(value_idx),
                    mask_index=self.feature_index.get(f"{mask_prefix}{short_name}"),
                    normalize=self.normalize_continuous,
                )
            )
        return out

    def _continuous_mask(self, seq: np.ndarray, spec: KEDGNVariableSpec) -> np.ndarray:
        if spec.mask_index is not None:
            return np.asarray(seq[:, spec.mask_index] > 0.5, dtype=bool)
        raw = np.asarray(seq[:, spec.value_index], dtype=np.float32)
        return np.isfinite(raw) & (np.abs(raw) > 1e-12)

    def _time_vector(
        self,
        seq: np.ndarray,
        usable_len: int,
        times_days: np.ndarray | None,
    ) -> np.ndarray:
        time_vector = np.zeros((seq.shape[0],), dtype=np.float32)
        if usable_len <= 0:
            return time_vector
        if times_days is not None:
            raw_time = np.asarray(times_days, dtype=np.float32)[:usable_len]
        elif "delta_days" in self.feature_index:
            delta = np.maximum(seq[:usable_len, self.feature_index["delta_days"]], 0.0)
            raw_time = np.cumsum(delta).astype(np.float32)
        else:
            raw_time = np.arange(usable_len, dtype=np.float32)
        time_vector[:usable_len] = raw_time / self.time_scale
        return time_vector

    def _avg_interval(self, time_vector: np.ndarray, observed: np.ndarray, usable_len: int) -> np.ndarray:
        avg = np.zeros_like(observed, dtype=np.float32)
        if usable_len <= 0:
            return avg
        start_time = float(time_vector[0])
        end_time = float(time_vector[usable_len - 1])
        fallback_span = max(end_time - start_time, 1.0 / self.time_scale)
        for var_idx in range(observed.shape[1]):
            obs_idx = np.where(observed[:usable_len, var_idx] > 0.5)[0]
            if obs_idx.size == 0:
                continue
            if obs_idx.size == 1:
                avg[obs_idx[0], var_idx] = fallback_span / 2.0
                continue
            obs_times = time_vector[obs_idx]
            gaps = np.diff(obs_times)
            left = np.empty_like(obs_times)
            right = np.empty_like(obs_times)
            left[0] = max(obs_times[0] - start_time, 0.0)
            left[1:] = gaps
            right[:-1] = gaps
            right[-1] = max(end_time - obs_times[-1], 0.0)
            avg[obs_idx, var_idx] = (left + right) / 2.0
        return avg

    def _build_descriptions(self) -> dict[str, str]:
        descriptions: dict[str, str] = {}
        icd_codes = {
            spec.name.removeprefix("icd::")
            for spec in self.specs
            if spec.kind == "icd" and spec.name != "icd::OTHER"
        }
        icd_lookup = _scan_icd_descriptions(self.patients_jsonl, icd_codes)
        for spec in self.specs:
            short = spec.name.split("::", 1)[1] if "::" in spec.name else spec.name
            if spec.kind == "icd":
                if short == "OTHER":
                    descriptions[spec.name] = (
                        "Other diagnosis bucket for rare or out-of-vocabulary ICD diagnosis codes observed in a visit."
                    )
                else:
                    title = icd_lookup.get(short, short)
                    descriptions[spec.name] = f"ICD diagnosis {short}: {title}."
            elif spec.kind == "lab":
                descriptions[spec.name] = LAB_DESCRIPTIONS.get(short, _fallback_description(short, "lab"))
            elif spec.kind == "omr":
                descriptions[spec.name] = OMR_DESCRIPTIONS.get(short, _fallback_description(short, "omr"))
        return descriptions


class KEDGNDataset(Dataset):
    def __init__(
        self,
        X_seq: np.ndarray,
        lengths: np.ndarray,
        labels: np.ndarray,
        label_mask: np.ndarray,
        adapter: KEDGNFeatureAdapter,
        *,
        X_static: np.ndarray | None = None,
        times_days: np.ndarray | None = None,
        meta_idx: np.ndarray | None = None,
    ):
        self.X_seq = np.asarray(X_seq, dtype=np.float32)
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.label_mask = np.asarray(label_mask, dtype=np.float32)
        self.adapter = adapter
        self.X_static = None if X_static is None else np.asarray(X_static, dtype=np.float32)
        self.times_days = None if times_days is None else np.asarray(times_days, dtype=np.float32)
        self.meta_idx = np.arange(len(self.labels), dtype=np.int64) if meta_idx is None else np.asarray(meta_idx, dtype=np.int64)

    @property
    def y(self) -> np.ndarray:
        return self.labels

    @property
    def y_mask(self) -> np.ndarray:
        return self.label_mask

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        times_days = None if self.times_days is None else self.times_days[idx]
        encoded = self.adapter.transform_sequence(
            self.X_seq[idx],
            int(self.lengths[idx]),
            times_days=times_days,
        )
        item = {
            "values": torch.as_tensor(encoded["values"], dtype=torch.float32),
            "observed_mask": torch.as_tensor(encoded["observed_mask"], dtype=torch.float32),
            "avg_interval": torch.as_tensor(encoded["avg_interval"], dtype=torch.float32),
            "times": torch.as_tensor(encoded["times"], dtype=torch.float32),
            "length": torch.as_tensor(int(self.lengths[idx]), dtype=torch.long),
            "label": torch.as_tensor(self.labels[idx], dtype=torch.float32),
            "label_mask": torch.as_tensor(self.label_mask[idx], dtype=torch.float32),
            "idx": int(self.meta_idx[idx]),
        }
        item["static"] = None if self.X_static is None else torch.as_tensor(self.X_static[idx], dtype=torch.float32)
        return item


def kedgn_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out = {
        "values": torch.stack([item["values"] for item in batch], dim=0),
        "observed_mask": torch.stack([item["observed_mask"] for item in batch], dim=0),
        "avg_interval": torch.stack([item["avg_interval"] for item in batch], dim=0),
        "times": torch.stack([item["times"] for item in batch], dim=0),
        "lengths": torch.stack([item["length"] for item in batch], dim=0),
        "label": torch.stack([item["label"] for item in batch], dim=0),
        "label_mask": torch.stack([item["label_mask"] for item in batch], dim=0),
        "idxs": torch.as_tensor([int(item["idx"]) for item in batch], dtype=torch.long),
    }
    static_items = [item["static"] for item in batch]
    out["static"] = None if static_items[0] is None else torch.stack(static_items, dim=0)
    return out


def ensure_kedgn_variable_reps(
    variable_metadata: list[dict[str, Any]],
    semantic_cfg: dict[str, Any] | None,
    *,
    logger=None,
) -> torch.Tensor:
    semantic_cfg = dict(semantic_cfg or {})
    source = str(semantic_cfg.get("source", "template")).lower()
    encoder = str(semantic_cfg.get("encoder", "plm")).lower()
    rep_dim = int(semantic_cfg.get("plm_rep_dim", semantic_cfg.get("rep_dim", 768)))
    model_name = str(semantic_cfg.get("model_name", "yikuan8/Clinical-Longformer"))
    cache_dir = Path(semantic_cfg.get("cache_dir", "data/stroke_prediction_standard_v2_1/kedgn_semantics"))
    cache_dir.mkdir(parents=True, exist_ok=True)

    texts = _semantic_texts(variable_metadata, source)
    digest = _semantic_digest(variable_metadata, texts, encoder, model_name, rep_dim)
    metadata_path = cache_dir / f"kedgn_variables_{digest}.json"
    reps_path = cache_dir / f"kedgn_var_reps_{digest}.pt"

    if reps_path.exists():
        reps = torch.load(reps_path, map_location="cpu")
        if tuple(reps.shape) != (len(variable_metadata), rep_dim):
            raise ValueError(
                f"Cached KEDGN semantic reps at {reps_path} have shape {tuple(reps.shape)}, "
                f"expected {(len(variable_metadata), rep_dim)}."
            )
        if logger is not None:
            logger.info(f"KEDGN semantic reps loaded from cache: {reps_path}")
        return reps.float()

    if logger is not None:
        logger.info(
            f"Building KEDGN semantic reps | encoder={encoder} | source={source} | "
            f"model={model_name} | variables={len(texts)}"
        )

    if encoder == "hash":
        reps = _hash_text_embeddings(texts, rep_dim)
    elif encoder == "plm":
        reps = _encode_texts_with_plm(
            texts,
            model_name=model_name,
            rep_dim=rep_dim,
            batch_size=int(semantic_cfg.get("batch_size", 32)),
            max_length=int(semantic_cfg.get("max_length", 128)),
            device=str(semantic_cfg.get("device", "cpu")),
            local_files_only=bool(semantic_cfg.get("local_files_only", True)),
        )
    else:
        raise ValueError(f"Unsupported KEDGN semantic encoder: {encoder}")

    torch.save(reps.float(), reps_path)
    with metadata_path.open("w") as handle:
        json.dump(
            {
                "source": source,
                "encoder": encoder,
                "model_name": model_name,
                "rep_dim": rep_dim,
                "texts": texts,
                "variables": variable_metadata,
            },
            handle,
            indent=2,
            sort_keys=True,
        )
    if logger is not None:
        logger.info(f"KEDGN semantic reps saved: {reps_path}")
    return reps.float()


def _semantic_texts(variable_metadata: list[dict[str, Any]], source: str) -> list[str]:
    texts = []
    for item in variable_metadata:
        name = str(item.get("name", ""))
        description = str(item.get("description", "") or name)
        if source == "name":
            texts.append(name.replace("::", " "))
        elif source == "template":
            texts.append(description)
        else:
            raise ValueError(f"Unsupported KEDGN semantic source: {source}. Use 'template' or 'name'.")
    return texts


def _semantic_digest(
    variable_metadata: list[dict[str, Any]],
    texts: list[str],
    encoder: str,
    model_name: str,
    rep_dim: int,
) -> str:
    payload = {
        "variables": [
            {"name": item.get("name"), "kind": item.get("kind"), "description": item.get("description")}
            for item in variable_metadata
        ],
        "texts": texts,
        "encoder": encoder,
        "model_name": model_name,
        "rep_dim": int(rep_dim),
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def _encode_texts_with_plm(
    texts: list[str],
    *,
    model_name: str,
    rep_dim: int,
    batch_size: int,
    max_length: int,
    device: str,
    local_files_only: bool,
) -> torch.Tensor:
    from transformers import AutoModel, AutoTokenizer

    if device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_name = device
    torch_device = torch.device(device_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only).to(torch_device)
    model.eval()

    outputs: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(texts), int(batch_size)):
            batch_texts = texts[start : start + int(batch_size)]
            tokens = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=int(max_length),
                return_tensors="pt",
            )
            tokens = {key: value.to(torch_device) for key, value in tokens.items()}
            encoded = model(**tokens).last_hidden_state[:, 0, :].detach().cpu()
            outputs.append(encoded)
    reps = torch.cat(outputs, dim=0).float()
    if reps.shape[1] != int(rep_dim):
        raise ValueError(f"PLM {model_name} produced dim={reps.shape[1]}, expected rep_dim={rep_dim}.")
    return reps


def _hash_text_embeddings(texts: list[str], rep_dim: int) -> torch.Tensor:
    rows = []
    for text in texts:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], byteorder="little", signed=False) % (2**32 - 1)
        rng = np.random.default_rng(seed)
        vec = rng.normal(loc=0.0, scale=1.0, size=(int(rep_dim),)).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        rows.append(vec)
    return torch.tensor(np.stack(rows, axis=0), dtype=torch.float32)


def _scan_icd_descriptions(patients_jsonl: Path | None, target_codes: set[str]) -> dict[str, str]:
    if patients_jsonl is None or not patients_jsonl.exists() or not target_codes:
        return {}
    remaining = set(target_codes)
    out: dict[str, str] = {}
    with patients_jsonl.open() as handle:
        for line in handle:
            if not remaining:
                break
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            visits = list(record.get("input_visits", []))
            index_visit = record.get("index_visit")
            if isinstance(index_visit, dict):
                visits.append(index_visit)
            for visit in visits:
                for item in visit.get("diagnoses_icd", []) or []:
                    code = str(item.get("code", "")).strip()
                    if code in remaining:
                        title = str(item.get("name", "") or item.get("long_title", "") or code).strip()
                        out[code] = title
                        remaining.discard(code)
                if not remaining:
                    break
    return out


def _fallback_description(name: str, kind: str) -> str:
    clean = str(name).replace("::", " ").replace("_", " ")
    return f"{kind} variable {clean} observed in the patient's longitudinal EHR history."
