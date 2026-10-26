"""One assessment is the durable result of one canonical timeseries request."""

from __future__ import annotations

from typing import Any

from .db import Storage
from .insights import clinical_comparators, data_summary, lab_trends
from .schemas import PredictionRequest
from .service import Predictor


class AssessmentService:
    def __init__(self, predictor: Predictor, storage: Storage, model_version_id: str):
        self.predictor = predictor
        self.storage = storage
        self.model_version_id = model_version_id

    def assess(
        self,
        request: PredictionRequest,
        *,
        source: str = "manual",
        source_filename: str | None = None,
        source_sha256: str | None = None,
        source_job_id: str | None = None,
        source_record_index: int | None = None,
        patient_ref: str | None = None,
        context: dict[str, Any] | None = None,
        requested_by: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        prediction = self.predictor.predict(request)
        result = {
            "patient_id": str(request.patient_id),
            "index_time": request.index_time.isoformat(),
            "prediction": prediction.model_dump(mode="json"),
            "comparators": clinical_comparators(request),
            "trends": lab_trends(request, self.storage.list_reference_ranges()),
            "data_summary": data_summary(request, prediction.history_visits_used),
        }
        assessment_id = self.storage.save_assessment(
            patient_id=str(request.patient_id),
            index_time_iso=request.index_time.isoformat(),
            model_version_id=self.model_version_id,
            source=source,
            input_data=request.model_dump(mode="json"),
            result=result,
            source_filename=source_filename,
            source_sha256=source_sha256,
            source_job_id=source_job_id,
            source_record_index=source_record_index,
            patient_ref=patient_ref, context=context, requested_by=requested_by, idempotency_key=idempotency_key,
        )
        return self.storage.get_assessment(assessment_id)
