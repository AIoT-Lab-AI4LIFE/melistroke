"""Single durable PostgreSQL job consumer for uploaded batches and XAI."""

from __future__ import annotations

import logging
import time

from pydantic import ValidationError

from .assessment import AssessmentService
from .db import Storage
from .schemas import PredictionRequest
from .service import Predictor, Settings


LOG = logging.getLogger(__name__)


def process_job(job: dict, service: AssessmentService) -> dict:
    store = service.storage
    payload = job["payload_json"]
    if job["kind"] == "explanation":
        assessment_id = payload["assessment_id"]
        input_data = store.get_assessment_input(assessment_id)
        if input_data is None:
            raise ValueError("Assessment không tồn tại")
        explanation = service.predictor.explain(PredictionRequest.model_validate(input_data))
        store.save_explanation(assessment_id, explanation)
        return {"assessment_id": assessment_id}

    if job["kind"] != "import":
        raise ValueError(f"Loại job không hỗ trợ: {job['kind']}")
    assessment_ids = []
    errors = []
    for index, record in enumerate(payload["records"]):
        try:
            request = PredictionRequest.model_validate(record)
            result = service.assess(
                request,
                source="upload",
                source_filename=payload["filename"],
                source_sha256=payload["sha256"],
                source_job_id=job["id"],
                source_record_index=index,
            )
            assessment_ids.append(result["assessment_id"])
        except (ValidationError, ValueError) as exc:
            errors.append({"record_index": index, "message": str(exc)[:1000]})
        store.update_job_progress(job["id"], {
            "total": len(payload["records"]),
            "processed": index + 1,
            "assessment_ids": assessment_ids,
            "errors": errors,
        })
    return {
        "total": len(payload["records"]),
        "processed": len(payload["records"]),
        "assessment_ids": assessment_ids,
        "errors": errors,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = Settings.from_env()
    store = Storage()
    store.initialize()
    predictor = Predictor(settings)
    service = AssessmentService(predictor, store, store.register_model(predictor.manifest()))
    store.requeue_interrupted_jobs()
    LOG.info("Stroke job worker ready")
    while True:
        try:
            job = store.claim_job()
            if job is None:
                time.sleep(2)
                continue
            job_store = store.for_tenant(job["tenant_id"])
            job_service = AssessmentService(predictor, job_store, service.model_version_id)
            try:
                result = process_job(job, job_service)
                job_store.finish_job(job["id"], result)
            except Exception as exc:
                LOG.error("Job %s failed (%s)", job["id"], type(exc).__name__)
                message = "Xử lý thất bại; mã lỗi: " + type(exc).__name__
                if job["kind"] == "explanation":
                    job_store.save_explanation(job["payload_json"]["assessment_id"], {
                        "status": "failed", "message": message
                    })
                job_store.fail_job(job["id"], message)
        except Exception as exc:
            LOG.error("Worker cannot reach PostgreSQL; retrying (%s)", type(exc).__name__)
            time.sleep(5)


if __name__ == "__main__":
    main()
