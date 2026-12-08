from __future__ import annotations

import json
import os
import re
from hashlib import sha256
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from threading import Lock

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

from src.haced.benchmark import HACEDDataset, build_haced_model, make_collate
from src.haced.checkpoints import load_haced_checkpoint
from src.haced.data import CANONICAL_RACE_CATEGORIES
from src.haced.data_builder import classify_stroke_code
from src.haced.multihorizon import resolve_horizon_keys, resolve_horizon_values

from .explain_utils import top_note_chunks, top_note_words
from .internal_features import target_like_features
from .metadata import LAB_CANONICAL_UNITS
from .schemas import HorizonPrediction, PredictionRequest, PredictionResponse


ROOT = Path(__file__).resolve().parents[1]


def _configured_path(name: str, default: str) -> Path:
    raw = Path(os.environ.get(name, default)).expanduser()
    return raw if raw.is_absolute() else ROOT / raw


@dataclass(frozen=True)
class Settings:
    config_path: Path
    experiment: str
    checkpoint_path: Path
    vocab_path: Path
    lab_stats_path: Path
    device: str
    threshold: float
    max_upload_bytes: int
    max_batch_size: int
    cors_origins: tuple[str, ...]

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            config_path=_configured_path("HACED_CONFIG_PATH", "configs/haced_stroke_internal_admission.yaml"),
            experiment=os.environ.get("HACED_EXPERIMENT", "scratch_phobert"),
            checkpoint_path=_configured_path(
                "HACED_CHECKPOINT_PATH",
                "results/haced/stroke_internal_admission_v3/HACED_Internal_Admission_PhoBERT_Scratch_5Fold/models/haced_fold_1_best.pth",
            ),
            vocab_path=_configured_path("HACED_VOCAB_PATH", "data/internal_stroke_admission_v3/icd_vocab_hybrid.json"),
            lab_stats_path=_configured_path("HACED_LAB_STATS_PATH", "stroke_inference/artifacts/lab_stats_phobert_fold_1.json"),
            device=os.environ.get("HACED_DEVICE", "cpu"),
            threshold=float(os.environ.get("HACED_THRESHOLD", "0.5")),
            max_upload_bytes=int(os.environ.get("HACED_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
            max_batch_size=int(os.environ.get("HACED_MAX_BATCH_SIZE", "100")),
            cors_origins=tuple(s.strip() for s in os.environ.get("HACED_CORS_ORIGINS", "").split(",") if s.strip()),
        )


class Predictor:
    def __init__(self, settings: Settings):
        self.settings = settings
        if not 0 < settings.threshold < 1:
            raise ValueError("HACED_THRESHOLD phải nằm trong (0, 1)")
        if settings.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("HACED_DEVICE yêu cầu CUDA nhưng CUDA không khả dụng")
        self.device = torch.device(settings.device)
        base_config = yaml.safe_load(settings.config_path.read_text(encoding="utf-8"))
        variant = (base_config.get("experiments") or {}).get(settings.experiment)
        if variant is None:
            raise ValueError(f"HACED_EXPERIMENT không tồn tại trong config: {settings.experiment}")
        self.config = self._merge_config(base_config, variant)
        local_encoder = os.environ.get("HACED_NOTE_ENCODER_PATH")
        if local_encoder:
            self.config["model"]["note_encoder_name"] = local_encoder
        if self.config["data"].get("note_text_key") != "notes_vi" or self.config["data"].get("notes_language") != "vi_original":
            raise ValueError("Inference PhoBERT yêu cầu notes_vi tiếng Việt gốc; không dùng notes tiếng Anh")
        if not self.config["model"].get("note_encoder_name"):
            raise ValueError("Inference PhoBERT thiếu model.note_encoder_name")
        expected_vocab = Path(self.config["data"]["icd_vocab_json"])
        if not expected_vocab.is_absolute():
            expected_vocab = ROOT / expected_vocab
        if settings.vocab_path.resolve() != expected_vocab.resolve():
            raise ValueError("HACED_VOCAB_PATH phải khớp data.icd_vocab_json của experiment đã train")
        self.lab_names = list(self.config["data"]["lab_names"])
        model_horizons = resolve_horizon_values(self.config)
        self.model_horizon_keys = resolve_horizon_keys(self.config)
        primary = list(self.config["task"]["primary_horizons_days"])
        self.horizon_indices = [model_horizons.index(day) for day in primary]
        self.horizons_days = primary
        self.horizon_keys = [self.model_horizon_keys[index] for index in self.horizon_indices]
        self.max_visits = int(self.config["data"]["max_visits"])
        self._lock = Lock()

        vocab = json.loads(settings.vocab_path.read_text(encoding="utf-8"))
        ranked = [code for code, _ in sorted(vocab.items(), key=lambda item: int(item[1]))]
        max_codes = self.config["data"].get("max_icd_codes", 256)
        self.icd_codes = ranked if max_codes in (None, 0) else ranked[:int(max_codes)]
        self.other_bucket = bool(self.config["data"].get("include_icd_other_bucket", True))

        stats = json.loads(settings.lab_stats_path.read_text(encoding="utf-8"))
        if stats.get("lab_names") != self.lab_names or stats.get("value_key") != "value":
            raise ValueError("Lab stats không khớp config; cần tạo lại artifact cho checkpoint này")
        checkpoint_fold = re.fullmatch(r"haced_fold_(\d+)_best\.pth", settings.checkpoint_path.name)
        if checkpoint_fold is None or stats.get("experiment") != settings.experiment or stats.get("fold_id") != int(checkpoint_fold.group(1)) or stats.get("cv_profile") != "five_fold":
            raise ValueError("Checkpoint và lab stats phải cùng experiment/fold 5-fold")
        self.lab_mean = np.asarray(stats["mean"], dtype=np.float32)
        self.lab_std = np.asarray(stats["std"], dtype=np.float32)
        if self.lab_mean.shape != (len(self.lab_names),) or self.lab_std.shape != self.lab_mean.shape or np.any(self.lab_std <= 0):
            raise ValueError("Lab stats không hợp lệ")

        self.tokenizer = AutoTokenizer.from_pretrained(self.config["model"]["note_encoder_name"])
        self.collate = make_collate(
            self.tokenizer,
            max_reason_len=int(self.config["training"].get("max_reason_tokens", 8)),
            use_notes=bool(self.config["model"].get("use_notes", False)),
            max_note_len=int(self.config["training"].get("max_note_tokens", 384)),
            note_mode=str(self.config["model"].get("note_mode", "patient")),
            max_note_chunks=int(self.config["training"].get("max_note_chunks", 1)),
            note_word_segmenter=str(self.config["model"].get("note_word_segmenter", "none")),
        )
        self.model = build_haced_model(
            self.config,
            num_icd_codes=len(self.icd_codes) + int(self.other_bucket),
            num_lab_items=len(self.lab_names),
            demo_input_dim=1 + 2 + len(CANONICAL_RACE_CATEGORIES),
            output_dim=len(model_horizons),
        )
        checkpoint = torch.load(settings.checkpoint_path, map_location="cpu", weights_only=True)
        self.checkpoint_compatibility = load_haced_checkpoint(self.model, checkpoint, strict=True)
        self.model.to(self.device).eval()
        del checkpoint

    @staticmethod
    def _merge_config(base: dict, override: dict) -> dict:
        merged = dict(base)
        for key, value in override.items():
            merged[key] = Predictor._merge_config(merged[key], value) if isinstance(value, dict) and isinstance(merged.get(key), dict) else value
        return merged

    def manifest(self) -> dict:
        def digest(path: Path) -> str:
            value = sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    value.update(chunk)
            return value.hexdigest()

        return {
            "checkpoint_sha256": digest(self.settings.checkpoint_path),
            "checkpoint_name": self.settings.checkpoint_path.name,
            "config_sha256": digest(self.settings.config_path),
            "vocab_sha256": digest(self.settings.vocab_path),
            "lab_stats_sha256": digest(self.settings.lab_stats_path),
            "metadata": {
                "experiment": self.settings.experiment,
                "encoder": self.config["model"]["note_encoder_name"],
                "note_text_key": self.config["data"]["note_text_key"],
                "horizon_keys": self.horizon_keys,
                "horizons_days": self.horizons_days,
                "lab_names": self.lab_names,
                "max_visits": self.max_visits,
            },
        }

    def _sample(self, request: PredictionRequest) -> dict:
        visits = []
        for visit in sorted(request.input_visits, key=lambda v: (v.admit_time, v.discharge_time)):
            value = visit.model_dump(mode="json")
            diagnoses = []
            for diagnosis in visit.diagnoses_icd:
                version, code = diagnosis.code.split(":", 1)
                flags = classify_stroke_code(code, int(version))
                diagnoses.append({"code": diagnosis.code, "raw_code": code, "icd_version": int(version), **flags})
            value["diagnoses_icd"] = diagnoses
            value["notes_vi"] = visit.notes_vi
            value["target_like_features"] = target_like_features(value)
            visits.append(value)
        if self.config["data"].get("visit_truncation", "head") == "tail":
            visits = visits[-self.max_visits:]
        else:
            visits = visits[:self.max_visits]
        rec = {"patient_id": str(request.patient_id), "input_visits": visits}
        ds = HACEDDataset(
            records=[rec],
            labels=np.zeros((1, len(self.model_horizon_keys)), dtype=np.float32),
            meta_idx=np.array([0]),
            icd_codes=self.icd_codes,
            include_icd_other_bucket=self.other_bucket,
            lab_names=self.lab_names,
            rationale_map={},
            max_visits=self.max_visits,
            use_rationale=False,
            lab_mean=self.lab_mean,
            lab_std=self.lab_std,
            lab_value_key="value",
            normalize_labs=True,
            use_notes=bool(self.config["model"].get("use_notes", False)),
            note_sources=self.config["data"].get("note_sources", ["discharge", "radiology"]),
            note_char_per_visit=self.config["data"].get("note_char_per_visit", 2000),
            note_text_key=self.config["data"]["note_text_key"],
            note_mode=self.config["model"].get("note_mode", "patient"),
            horizon_days=resolve_horizon_values(self.config),
            time_unit=self.config["data"].get("time_unit", "days"),
            visit_time_key=self.config["data"].get("visit_time_key", "admit_time"),
            icd_source_prefix_size=self.config["data"].get("icd_source_prefix_size"),
            activate_other_for_residual_icd=bool(self.config["data"].get("activate_other_for_residual_icd", False)),
        )
        return ds[0]

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        if any(visit.demographics.race != "OTHER" for visit in request.input_visits):
            raise ValueError("Cohort huấn luyện PhoBERT chỉ mã hóa race=OTHER; không nhập nhóm race khác")
        unknown_labs = sorted({lab.name for visit in request.input_visits for lab in visit.labs} - set(self.lab_names))
        if unknown_labs:
            raise ValueError(f"Lab name không có trong model: {', '.join(unknown_labs)}")
        for visit in request.input_visits:
            for lab in visit.labs:
                expected_unit = LAB_CANONICAL_UNITS[lab.name]
                if lab.unit != expected_unit:
                    raise ValueError(f"Lab {lab.name} cần đơn vị chuẩn {expected_unit}; nhận {lab.unit!r}")
        sample = self._sample(request)
        # Serialize calls to bound PhoBERT chunk-encoder memory per worker.
        with self._lock, torch.inference_mode():
            batch = {key: value.to(self.device) if torch.is_tensor(value) else value for key, value in self.collate([sample]).items()}
            probabilities = self.model(batch)["probabilities"][0].detach().cpu().tolist()
        horizons = [
            HorizonPrediction(
                label=label,
                horizon_days=days,
                end_time=request.index_time + timedelta(days=days),
                probability=float(probabilities[index]),
                predicted=probabilities[index] >= self.settings.threshold,
            )
            for label, days, index in zip(self.horizon_keys, self.horizons_days, self.horizon_indices, strict=True)
        ]
        return PredictionResponse(
            patient_id=str(request.patient_id),
            index_time=request.index_time,
            history_visits_used=int(sample["visit_mask"].sum()),
            threshold=self.settings.threshold,
            horizons=horizons,
        )

    def explain(self, request: PredictionRequest) -> dict:
        """Counterfactual input removal for every horizon, without labels or cohort data."""
        sample = self._sample(request)
        with self._lock, torch.inference_mode():
            batch = {
                key: value.to(self.device) if torch.is_tensor(value) else value
                for key, value in self.collate([sample]).items()
            }
            full = self.model(batch, return_explanations=True)
            baseline = full["probabilities"][0].detach().cpu().tolist()
            effects = []
            targets = {
                "structured": ("icd_seq", "lab_seq", "lab_mask", "demo", "time_intervals", "elapsed_time"),
                "notes": ("note_mask",),
                "icd": ("icd_seq",),
                "labs": ("lab_seq", "lab_mask"),
                "demographics": ("demo",),
                "visit_timing": ("time_intervals", "elapsed_time"),
            }
            for name, tensors in targets.items():
                if any(key not in batch for key in tensors):
                    continue
                if name == "notes" and not bool(batch["note_mask"].any()):
                    continue
                changed = {key: value.clone() if torch.is_tensor(value) else value for key, value in batch.items()}
                for key in tensors:
                    changed[key].zero_()
                without = self.model(changed)["probabilities"][0].detach().cpu().tolist()
                effects.append({
                    "name": name,
                    "delta_probability": [round(a - b, 6) for a, b in zip(baseline, without, strict=True)],
                })

            attention = full["visit_attention_fused"][0].detach().cpu()
            visit_count = int(batch["visit_mask"][0].sum().item())
            model_visits = sorted(request.input_visits, key=lambda v: (v.admit_time, v.discharge_time))
            if self.config["data"].get("visit_truncation", "head") == "tail":
                model_visits = model_visits[-self.max_visits:]
            else:
                model_visits = model_visits[:self.max_visits]
            mean_attention = attention[self.horizon_indices, :visit_count].mean(dim=0)
            top_indices = torch.topk(mean_attention, k=min(3, visit_count)).indices.tolist()
            selected = sorted(set(top_indices + [visit_count - 1]))
            visit_effects = []
            for index in selected:
                changed = {key: value.clone() if torch.is_tensor(value) else value for key, value in batch.items()}
                for key in ("icd_seq", "lab_seq", "lab_mask", "time_intervals", "elapsed_time"):
                    changed[key][:, index].zero_()
                if "note_mask" in changed and changed["note_mask"].dim() == 3:
                    changed["note_mask"][:, index].zero_()
                without = self.model(changed)["probabilities"][0].detach().cpu().tolist()
                visit_effects.append({
                    "visit_id": str(model_visits[index].visit_id) if model_visits[index].visit_id is not None else f"visit-{index + 1}",
                    "visit_index": index + 1,
                    "discharge_time": model_visits[index].discharge_time.isoformat(),
                    "attention": [round(float(attention[h, index]), 6) for h in self.horizon_indices],
                    "delta_probability": [round(a - b, 6) for a, b in zip(baseline, without, strict=True)],
                })

            note_tokens = []
            note_chunks = []
            note_attention = full.get("note_attention")
            if note_attention is not None and "note_ids" in batch and batch["note_ids"].dim() == 3:
                note_tokens = top_note_words(
                    self.tokenizer,
                    batch["note_ids"][0, :visit_count].detach().cpu().tolist(),
                    batch["note_mask"][0, :visit_count].detach().cpu().tolist(),
                    note_attention[0, :visit_count].detach().cpu().tolist(),
                    mean_attention[:visit_count].tolist(),
                )
            elif note_attention is not None and "note_ids" in batch and batch["note_ids"].dim() == 4:
                note_chunks = top_note_chunks(
                    batch["note_mask"][0, :visit_count].detach().cpu(),
                    note_attention[0, :visit_count].detach().cpu(),
                    mean_attention[:visit_count],
                )

        def select_horizons(values):
            return [round(float(values[index]), 6) for index in self.horizon_indices]

        for item in effects:
            item["delta_probability"] = select_horizons(item["delta_probability"])
        for item in visit_effects:
            item["delta_probability"] = select_horizons(item["delta_probability"])

        return {
            "status": "completed",
            "method": "input_ablation",
            "horizon_labels": self.horizon_keys,
            "baseline_probabilities": select_horizons(baseline),
            "group_effects": effects,
            "selected_visit_effects": visit_effects,
            "note_attention_tokens": note_tokens,
            "note_attention_chunks": note_chunks,
            "interpretation_vi": "Delta là xác suất gốc trừ xác suất khi bỏ nhóm dữ liệu; không phải tác động nhân quả và không cộng thành 100%.",
            "token_note_vi": "Độ chú ý trên các đoạn note chỉ phản ánh attention, không phải mức đóng góp nhân quả; điểm dự báo chưa hiệu chuẩn xác suất.",
        }
