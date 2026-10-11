from __future__ import annotations

from datetime import datetime
from math import isfinite
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Diagnosis(BaseModel):
    model_config = ConfigDict(extra="ignore")
    code: str = Field(description="Mã ICD chuẩn có phiên bản, ví dụ 10:I63 hoặc 9:43411")

    @field_validator("code")
    @classmethod
    def check_code(cls, value: str) -> str:
        parts = value.strip().upper().split(":", 1)
        if len(parts) != 2 or parts[0] not in {"9", "10"} or not parts[1].replace(".", "").isalnum():
            raise ValueError("code phải có dạng 9:CODE hoặc 10:CODE")
        return f"{parts[0]}:{parts[1].replace('.', '')}"


class Lab(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    value: float
    unit: str | None = None
    first_charttime: datetime | None = None
    last_charttime: datetime | None = None
    reference_low: float | None = None
    reference_high: float | None = None
    reference_source: str | None = None

    @field_validator("value")
    @classmethod
    def finite_value(cls, value: float) -> float:
        if not isfinite(value):
            raise ValueError("lab.value phải là số hữu hạn")
        return value

    @model_validator(mode="after")
    def reference_order(self) -> "Lab":
        for bound in (self.reference_low, self.reference_high):
            if bound is not None and not isfinite(bound):
                raise ValueError("Khoảng tham chiếu lab phải là số hữu hạn")
        if self.reference_low is not None and self.reference_high is not None:
            if self.reference_low > self.reference_high:
                raise ValueError("Khoảng tham chiếu lab không hợp lệ")
        if (self.reference_low is not None or self.reference_high is not None) and not self.unit:
            raise ValueError("Lab cần đơn vị khi có khoảng tham chiếu")
        return self


class ClinicalContext(BaseModel):
    """Optional, documented snapshot for clinical comparators; HACED ignores it."""

    model_config = ConfigDict(extra="ignore")
    recorded_at: datetime | None = None
    systolic_bp: float | None = Field(default=None, ge=0)
    diastolic_bp: float | None = Field(default=None, ge=0)
    bmi: float | None = Field(default=None, ge=0)
    smoking_status: Literal["current", "former_or_never", "unknown"] | None = None
    atrial_fibrillation: bool | None = None
    heart_failure: bool | None = None
    hypertension: bool | None = None
    diabetes: bool | None = None
    prior_stroke: bool | None = None
    prior_tia: bool | None = None
    vascular_disease: bool | None = None
    cardiovascular_disease: bool | None = None
    hypertension_treatment: bool | None = None
    lvh: bool | None = None


class Demographics(BaseModel):
    model_config = ConfigDict(extra="ignore")
    age: float = Field(ge=0, le=120)
    sex: str
    race: str = "OTHER"

    @field_validator("sex")
    @classmethod
    def check_sex(cls, value: str) -> str:
        value = value.upper().strip()
        if value not in {"M", "F", "UNKNOWN"}:
            raise ValueError("sex phải là M, F hoặc UNKNOWN")
        return value


class Visit(BaseModel):
    model_config = ConfigDict(extra="ignore")
    visit_id: int | str | None = None
    admit_time: datetime
    discharge_time: datetime
    demographics: Demographics
    diagnoses_icd: list[Diagnosis] = Field(default_factory=list)
    labs: list[Lab] = Field(default_factory=list)
    notes: dict[str, str] = Field(default_factory=dict, description="Legacy translated notes; ignored by PhoBERT")
    notes_vi: dict[str, str] = Field(default_factory=dict, description="Original Vietnamese discharge/radiology notes used by PhoBERT")
    note_meta: dict[str, dict[str, Any]] = Field(default_factory=dict)
    visit_context: dict[str, Any] = Field(default_factory=dict)
    medications: list[dict[str, Any]] = Field(default_factory=list)
    omr: list[dict[str, Any]] = Field(default_factory=list)
    clinical_context: ClinicalContext | None = None

    @field_validator("diagnoses_icd", mode="before")
    @classmethod
    def code_strings(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [{"code": item} if isinstance(item, str) else item for item in value]
        return value

    @model_validator(mode="after")
    def chronology(self) -> "Visit":
        if any(text.strip() for text in self.notes.values()) and not any(text.strip() for text in self.notes_vi.values()):
            raise ValueError("PhoBERT chỉ dùng notes_vi tiếng Việt gốc; không gửi note qua trường notes")
        try:
            if self.admit_time > self.discharge_time:
                raise ValueError("admit_time phải trước hoặc bằng discharge_time")
        except TypeError as exc:
            raise ValueError("admit_time và discharge_time phải cùng quy ước timezone") from exc
        if len({lab.name for lab in self.labs}) != len(self.labs):
            raise ValueError("Mỗi tên lab chỉ được xuất hiện một lần trong một visit")
        for i, lab in enumerate(self.labs):
            if lab.first_charttime and lab.last_charttime:
                try:
                    if lab.first_charttime > lab.last_charttime:
                        raise ValueError(f"labs[{i}].first_charttime phải trước hoặc bằng last_charttime")
                except TypeError as exc:
                    raise ValueError("Thời gian lab phải cùng quy ước timezone với visit") from exc
            for field in ("first_charttime", "last_charttime"):
                timestamp = getattr(lab, field)
                if timestamp is not None:
                    try:
                        if timestamp > self.discharge_time:
                            raise ValueError(f"labs[{i}].{field} phải trước hoặc bằng discharge_time")
                    except TypeError as exc:
                        raise ValueError("Thời gian lab phải cùng quy ước timezone với visit") from exc
        if self.clinical_context and self.clinical_context.recorded_at:
            try:
                if self.clinical_context.recorded_at > self.discharge_time:
                    raise ValueError("clinical_context.recorded_at phải trước hoặc bằng discharge_time")
            except TypeError as exc:
                raise ValueError("Thời gian clinical_context phải cùng quy ước timezone với visit") from exc
        return self


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    patient_id: str | int = Field(description="ID do client đặt; trả lại trong response")
    index_time: datetime = Field(description="Thời điểm dự đoán, theo cùng timezone với các visit")
    input_visits: list[Visit] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def chronology(self) -> "PredictionRequest":
        for i, visit in enumerate(self.input_visits):
            try:
                if visit.discharge_time >= self.index_time:
                    raise ValueError(f"input_visits[{i}].discharge_time phải trước index_time")
            except TypeError as exc:
                raise ValueError("index_time và visit times phải cùng quy ước timezone") from exc
            for source, metadata in visit.note_meta.items():
                available = metadata.get("last_available_time")
                if available:
                    try:
                        timestamp = datetime.fromisoformat(str(available))
                        if timestamp >= self.index_time:
                            raise ValueError(f"input_visits[{i}].note_meta.{source}.last_available_time phải trước index_time")
                    except TypeError as exc:
                        raise ValueError("Thời gian note phải cùng quy ước timezone với index_time") from exc
                    except ValueError as exc:
                        if "phải trước index_time" in str(exc):
                            raise
                        raise ValueError(f"note_meta.{source}.last_available_time không hợp lệ") from exc
        return self


class HorizonPrediction(BaseModel):
    label: str
    horizon_days: int
    end_time: datetime
    probability: float
    predicted: bool


class PredictionResponse(BaseModel):
    patient_id: str
    index_time: datetime
    history_visits_used: int
    threshold: float
    horizons: list[HorizonPrediction]


class BatchResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]


class LabFieldMetadata(BaseModel):
    name: str
    label_vi: str
    unit: str | None = None


class HorizonFieldMetadata(BaseModel):
    label: str
    horizon_days: int
    label_vi: str


class FileColumnMetadata(BaseModel):
    name: str
    label_vi: str
    required: bool


class SchemaResponse(BaseModel):
    label_keys: list[str]
    horizons_days: list[int]
    lab_names: list[str]
    max_visits_used: int
    threshold: float
    csv_xlsx_columns: list[str]
    file_formats: list[str]
    notes: str
    labs: list[LabFieldMetadata]
    horizons: list[HorizonFieldMetadata]
    csv_xlsx_fields: list[FileColumnMetadata]
    field_labels_vi: dict[str, str]
    form_fields: list[dict[str, Any]]
    lab_reference_ranges: list[dict[str, Any]] = Field(default_factory=list)
