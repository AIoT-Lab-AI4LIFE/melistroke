"""KEDGN, ported from ``src/sequence`` on `main` and run on the HACED harness.

Copied verbatim from the branch that produced the paper's MIMIC-IV numbers, with
only import paths changed:

  * ``KEDGNFeatureAdapter`` and the variable-semantics helpers from
    ``src/sequence/kedgn_dataset.py`` -- reshape the per-visit feature row into
    KEDGN's variable-level view: every ICD slot is a binary state variable
    observed at each real visit, every lab is a continuous variable carrying its
    own observation mask, so genuinely missing measurements are never imputed.
  * ``KEDGNClassifier`` and its graph-recurrent cell from ``src/sequence/kedgn.py``.

Two pieces of state are fitted, and both must come from the training fold only:
the per-variable normalisation statistics, and the PLM variable embeddings.
The embeddings are content-addressed -- ``ensure_kedgn_variable_reps`` hashes the
variable list and caches under ``data/<cohort>/kedgn_semantics/``, so pointing a
new cohort at its own directory regenerates them automatically. No API key and no
hand-made file: the MIMIC ``kedgn_semantics/`` directory is just such a cache.
"""

from __future__ import annotations

import hashlib
import csv
import gzip
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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

# WHO category I64 is present in the Vietnamese cohort but absent from the US
# billing dictionary distributed with MIMIC-IV because ICD-10-CM generally
# requires a more specific billable descendant.
ICD_TITLE_OVERRIDES = {
    "10:I64": "Stroke, not specified as hemorrhage or infarction",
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
        icd_descriptions_path: str | Path | None = None,
        include_icd: bool = True,
        include_labs: bool = True,
        include_omr: bool = True,
        normalize_continuous: bool = True,
        time_scale: float = 365.0,
    ):
        self.feature_names = [str(name) for name in feature_names]
        self.feature_index = {name: i for i, name in enumerate(self.feature_names)}
        self.patients_jsonl = None if patients_jsonl is None else Path(patients_jsonl)
        self.icd_descriptions_path = (
            None if icd_descriptions_path is None else Path(icd_descriptions_path)
        )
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
        # Admission-v3 intentionally keeps only codes in the canonical JSONL.
        # Load the MIMIC-IV ICD dictionary first (standard English titles), then
        # let any titles explicitly present in the cohort fill remaining gaps.
        icd_lookup = _load_icd_dictionary(self.icd_descriptions_path, icd_codes)
        missing_codes = icd_codes.difference(icd_lookup)
        icd_lookup.update(_scan_icd_descriptions(self.patients_jsonl, missing_codes))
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


def _load_icd_dictionary(path: Path | None, target_codes: set[str]) -> dict[str, str]:
    """Load standard ICD titles from MIMIC's d_icd_diagnoses CSV(.gz)."""
    if path is None or not path.exists() or not target_codes:
        return {}
    opener = gzip.open if path.suffix == ".gz" else open
    out: dict[str, str] = {
        code: title for code, title in ICD_TITLE_OVERRIDES.items() if code in target_codes
    }
    category_titles: dict[tuple[str, str], str] = {}
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"icd_code", "icd_version", "long_title"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"KEDGN ICD dictionary {path} needs columns {sorted(required)}; "
                f"found {reader.fieldnames}"
            )
        for row in reader:
            version = str(row["icd_version"]).strip()
            body = str(row["icd_code"]).strip().upper()
            code = f"{version}:{body}"
            title = str(row.get("long_title") or "").strip()
            if len(body) == 3 and title:
                category_titles[(version, body)] = title
            if code in target_codes:
                if title:
                    out[code] = title
    # Bach Mai sometimes records WHO four-character categories that are not
    # independently billable in ICD-10-CM.  Using the official three-character
    # parent title is clinically meaningful and safer than a fabricated label.
    for code in target_codes.difference(out):
        version, _, body = code.partition(":")
        parent_title = category_titles.get((version, body[:3]))
        if parent_title:
            out[code] = f"{parent_title} (category {body})"
    return out


def _fallback_description(name: str, kind: str) -> str:
    clean = str(name).replace("::", " ").replace("_", " ")
    return f"{kind} variable {clean} observed in the patient's longitudinal EHR history."

class KEDGNValueEncoder(nn.Module):
    def __init__(self, output_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(1, int(output_dim)),
            nn.ReLU(),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.encoder(values.unsqueeze(-1))


class KEDGNTimeEncoder(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        embed_dim = int(embed_dim)
        if embed_dim < 2:
            raise ValueError("KEDGN time embedding dimension must be >= 2.")
        self.periodic = nn.Linear(1, embed_dim - 1)
        self.linear = nn.Linear(1, 1)

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        if times.dim() == 2:
            times = times.unsqueeze(-1).unsqueeze(-1)
        elif times.dim() == 3:
            times = times.unsqueeze(-1)
        else:
            raise ValueError(f"Expected times with shape [B,T] or [B,T,V], got {tuple(times.shape)}.")
        return torch.cat([self.linear(times), torch.sin(self.periodic(times))], dim=-1)


class KEDGNMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(output_dim)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class KEDGNVariableParamLinear(nn.Module):
    """Variable-specific linear layer parameterized by semantic query vectors.

    This follows KEDGN's MLP_Param block: a query vector selects a per-variable
    linear map from a shared weight pool.
    """

    def __init__(self, input_dim: int, output_dim: int, query_dim: int):
        super().__init__()
        self.weight_pool = nn.Parameter(torch.empty(int(query_dim), int(input_dim), int(output_dim)))
        self.bias_pool = nn.Parameter(torch.empty(int(query_dim), int(output_dim)))
        nn.init.xavier_uniform_(self.weight_pool)
        nn.init.xavier_uniform_(self.bias_pool)

    def forward(self, x: torch.Tensor, query_vectors: torch.Tensor) -> torch.Tensor:
        weights = torch.einsum("nq,qio->nio", query_vectors, self.weight_pool)
        bias = torch.einsum("nq,qo->no", query_vectors, self.bias_pool)
        return torch.bmm(x.unsqueeze(1), weights).squeeze(1) + bias


class KEDGNGraphGRUCell(nn.Module):
    def __init__(self, hidden_dim: int, query_dim: int):
        super().__init__()
        hidden_dim = int(hidden_dim)
        gate_input = 2 * hidden_dim + 1
        self.update_gate = KEDGNVariableParamLinear(gate_input, hidden_dim, int(query_dim))
        self.reset_gate = KEDGNVariableParamLinear(gate_input, hidden_dim, int(query_dim))
        self.candidate_gate = KEDGNVariableParamLinear(gate_input, hidden_dim, int(query_dim))

    def forward(
        self,
        x_aug: torch.Tensor,
        h: torch.Tensor,
        query_vectors: torch.Tensor,
        adj: torch.Tensor,
        observed_idx: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        batch_idx, node_idx = observed_idx
        if batch_idx.numel() == 0:
            return h

        combined = torch.cat([x_aug, h], dim=-1)
        combined = torch.bmm(adj, combined)
        selected_combined = combined[batch_idx, node_idx]
        selected_query = query_vectors[batch_idx, node_idx]
        selected_h = h[batch_idx, node_idx]

        reset = torch.sigmoid(self.reset_gate(selected_combined, selected_query))
        update = torch.sigmoid(self.update_gate(selected_combined, selected_query))

        h_reset = h.clone()
        h_reset[batch_idx, node_idx] = reset * selected_h
        combined_new = torch.cat([x_aug, h_reset], dim=-1)
        candidate = torch.tanh(self.candidate_gate(combined_new[batch_idx, node_idx], selected_query))

        h_next = h.clone()
        h_next[batch_idx, node_idx] = (1.0 - update) * selected_h + update * candidate
        return h_next


class KEDGNDynamicGraphRNN(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_variables: int,
        rarity_alpha: float = 1.0,
        query_dim: int = 5,
        node_emb_dim: int = 16,
        plm_rep_dim: int = 768,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_variables = int(num_variables)
        self.rarity_alpha = float(rarity_alpha)
        self.gated_update = KEDGNGraphGRUCell(self.hidden_dim, int(query_dim))
        self.rarity_weight = nn.Parameter(torch.randn(self.num_variables, self.num_variables))
        self.query_projection = KEDGNMLP(int(plm_rep_dim), 2 * self.hidden_dim, int(query_dim))
        self.node_projection = KEDGNMLP(int(plm_rep_dim), 2 * self.hidden_dim, int(node_emb_dim))

    def forward(
        self,
        obs_emb: torch.Tensor,
        observed_mask: torch.Tensor,
        lengths: torch.Tensor,
        avg_interval: torch.Tensor,
        variable_reps: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, steps, num_variables, _ = obs_emb.shape
        if num_variables != self.num_variables:
            raise ValueError(f"KEDGN expected {self.num_variables} variables, got {num_variables}.")

        device = obs_emb.device
        dtype = obs_emb.dtype
        observed_mask = observed_mask.to(device=device, dtype=dtype)
        lengths = lengths.to(device=device).long().view(-1)

        h = obs_emb.new_zeros((batch_size, num_variables, self.hidden_dim))
        output = obs_emb.new_zeros((batch_size, num_variables, self.hidden_dim))
        eye = torch.eye(num_variables, device=device, dtype=dtype).unsqueeze(0)

        variable_reps = variable_reps.to(device=device, dtype=dtype)
        variable_reps = variable_reps.unsqueeze(0).expand(batch_size, -1, -1)
        query_vectors = self.query_projection(variable_reps)

        node_embeddings = F.normalize(self.node_projection(variable_reps), p=2, dim=-1)
        semantic_adj = torch.softmax(torch.bmm(node_embeddings, node_embeddings.transpose(1, 2)), dim=-1)

        total_observed = observed_mask.sum(dim=1)
        max_steps = int(lengths.max().item()) if lengths.numel() else 0
        for step in range(max_steps):
            valid_step = step < lengths
            cur_mask = (observed_mask[:, step] > 0.5) & valid_step.unsqueeze(-1)
            cur_obs = obs_emb[:, step]
            cur_avg_interval = avg_interval[:, step].to(device=device, dtype=dtype)

            rarity_score = self.rarity_alpha * torch.tanh(cur_avg_interval / (total_observed + 1.0))
            rarity_row = rarity_score.unsqueeze(2).expand(-1, -1, num_variables)
            rarity_col = rarity_score.unsqueeze(1).expand(-1, num_variables, -1)
            rarity_matrix = -self.rarity_weight.to(dtype=dtype).unsqueeze(0) * torch.abs(rarity_row - rarity_col)

            adj_mask = (cur_mask.unsqueeze(1) & cur_mask.unsqueeze(2)).to(dtype=dtype)
            cur_adj = semantic_adj * (1.0 + rarity_matrix) * adj_mask * (1.0 - eye) + eye

            observed_idx = torch.where(cur_mask)
            if observed_idx[0].numel() > 0:
                x_aug = torch.cat([cur_obs, rarity_score.unsqueeze(-1)], dim=-1)
                h = self.gated_update(x_aug, h, query_vectors, cur_adj, observed_idx)

            ended = torch.where(step == (lengths - 1))[0]
            if ended.numel() > 0:
                output[ended] = h[ended]

        return output


class KEDGNClassifier(nn.Module):
    """KEDGN adapted to masked multi-horizon stroke prediction.

    The architecture keeps the core KEDGN forward path: semantic variable
    embeddings generate both variable-specific recurrent parameters and a
    semantic graph, while observed variables are updated through a rarity-aware
    graph recurrent cell without imputing missing variables.
    """

    def __init__(
        self,
        num_variables: int,
        num_horizons: int,
        hidden_dim: int = 12,
        static_dim: int = 0,
        classifier_hidden: int = 200,
        rarity_alpha: float = 1.0,
        query_vector_dim: int = 5,
        node_emb_dim: int = 16,
        plm_rep_dim: int = 768,
        variable_reps: torch.Tensor | None = None,
        use_static: bool = True,
    ):
        super().__init__()
        self.num_variables = int(num_variables)
        self.num_horizons = int(num_horizons)
        self.hidden_dim = int(hidden_dim)
        self.static_dim = int(static_dim) if use_static else 0

        self.value_encoder = KEDGNValueEncoder(self.hidden_dim)
        self.time_encoder = KEDGNTimeEncoder(self.hidden_dim)
        self.type_embedding = nn.Embedding(self.num_variables, self.hidden_dim)
        self.dynamic_rnn = KEDGNDynamicGraphRNN(
            hidden_dim=self.hidden_dim,
            num_variables=self.num_variables,
            rarity_alpha=float(rarity_alpha),
            query_dim=int(query_vector_dim),
            node_emb_dim=int(node_emb_dim),
            plm_rep_dim=int(plm_rep_dim),
        )

        if variable_reps is None:
            self.register_buffer("variable_reps", torch.empty(0), persistent=True)
        else:
            reps = torch.as_tensor(variable_reps, dtype=torch.float32)
            if reps.shape != (self.num_variables, int(plm_rep_dim)):
                raise ValueError(
                    f"variable_reps must have shape {(self.num_variables, int(plm_rep_dim))}, got {tuple(reps.shape)}."
                )
            self.register_buffer("variable_reps", reps, persistent=True)

        classifier_input = self.num_variables
        if self.static_dim > 0:
            self.static_projection = nn.Linear(self.static_dim, self.num_variables)
            classifier_input += self.num_variables
        else:
            self.static_projection = None

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input, int(classifier_hidden)),
            nn.ReLU(),
            nn.Linear(int(classifier_hidden), self.num_horizons),
        )

    def forward(
        self,
        values: torch.Tensor,
        observed_mask: torch.Tensor,
        lengths: torch.Tensor,
        avg_interval: torch.Tensor,
        times: torch.Tensor,
        static: torch.Tensor | None = None,
        variable_reps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if values.dim() != 3:
            raise ValueError(f"KEDGN values must have shape [B,T,V], got {tuple(values.shape)}.")
        if observed_mask.shape != values.shape:
            raise ValueError(
                f"KEDGN observed_mask shape {tuple(observed_mask.shape)} does not match values {tuple(values.shape)}."
            )

        mask = observed_mask.to(device=values.device, dtype=values.dtype)
        value_emb = self.value_encoder(values) * mask.unsqueeze(-1)
        time_emb = self.time_encoder(times.to(device=values.device, dtype=values.dtype)) * mask.unsqueeze(-1)
        type_emb = self.type_embedding.weight.unsqueeze(0).unsqueeze(0).expand(values.size(0), values.size(1), -1, -1)
        obs_emb = (value_emb + time_emb + type_emb) * mask.unsqueeze(-1)

        reps = variable_reps
        if reps is None:
            if self.variable_reps.numel() == 0:
                raise ValueError("KEDGN variable_reps were not initialized and were not provided to forward().")
            reps = self.variable_reps

        last_hidden = self.dynamic_rnn(
            obs_emb=obs_emb,
            observed_mask=mask,
            lengths=lengths,
            avg_interval=avg_interval,
            variable_reps=reps,
        )
        patient_features = last_hidden.sum(dim=-1)
        if self.static_projection is not None and static is not None:
            static_features = self.static_projection(static.to(device=values.device, dtype=values.dtype))
            patient_features = torch.cat([patient_features, static_features], dim=-1)
        return self.classifier(patient_features)
