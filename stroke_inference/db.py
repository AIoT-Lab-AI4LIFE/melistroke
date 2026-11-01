"""PostgreSQL persistence for assessments, reference ranges, and durable jobs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from .request_context import current_tenant
from .review import review_intent


MIGRATIONS = Path(__file__).parent / "migrations"


class IdempotencyConflict(ValueError):
    pass


class Storage:
    def __init__(self, database_url: str | None = None, tenant_id: str | None = None):
        self.database_url = database_url or os.environ.get(
            "STROKE_DATABASE_URL", "postgresql://stroke:stroke@localhost:5432/stroke"
        )
        self._tenant_id = tenant_id or os.environ.get("MELIDATA_TENANT_ID", "development")

    @property
    def tenant_id(self):
        return current_tenant.get() or self._tenant_id

    def for_tenant(self, tenant_id: str) -> "Storage":
        return Storage(self.database_url, tenant_id)

    def _connect(self):
        return psycopg.connect(self.database_url, row_factory=dict_row)

    def initialize(self) -> None:
        with self._connect() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(83240719)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
            )
            for path in sorted(MIGRATIONS.glob("*.sql")):
                version = path.stem
                exists = conn.execute("SELECT 1 FROM schema_migrations WHERE version = %s", (version,)).fetchone()
                if exists:
                    continue
                conn.execute(path.read_text(encoding="utf-8"))
                conn.execute(
                    "INSERT INTO schema_migrations (version) VALUES (%s) ON CONFLICT DO NOTHING",
                    (version,),
                )

    def healthy(self) -> bool:
        with self._connect() as conn:
            return conn.execute("SELECT 1 AS ok").fetchone()["ok"] == 1

    def register_model(self, manifest: dict[str, Any]) -> str:
        model_id = str(uuid4())
        with self._connect() as conn:
            row = conn.execute(
                """
                INSERT INTO model_versions
                    (id, checkpoint_sha256, checkpoint_name, config_sha256, vocab_sha256,
                     lab_stats_sha256, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (checkpoint_sha256, config_sha256, vocab_sha256, lab_stats_sha256)
                    DO UPDATE SET metadata = model_versions.metadata
                RETURNING id
                """,
                (
                    model_id, manifest["checkpoint_sha256"], manifest["checkpoint_name"],
                    manifest["config_sha256"], manifest["vocab_sha256"],
                    manifest["lab_stats_sha256"], Jsonb(manifest["metadata"]),
                ),
            ).fetchone()
        return str(row["id"])

    def list_reference_ranges(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT lab_name, unit, sex, age_min, age_max, low, high, source,
                       effective_from, effective_to
                FROM lab_reference_ranges
                WHERE active
                ORDER BY lab_name, unit, created_at DESC, id DESC
                """
            ).fetchall()
        return [
            {**row,
             "effective_from": row["effective_from"].isoformat() if row["effective_from"] else None,
             "effective_to": row["effective_to"].isoformat() if row["effective_to"] else None}
            for row in rows
        ]

    def save_assessment(
        self,
        *,
        patient_id: str,
        index_time_iso: str,
        model_version_id: str,
        source: str,
        input_data: dict[str, Any],
        result: dict[str, Any],
        source_filename: str | None = None,
        source_sha256: str | None = None,
        source_job_id: str | None = None,
        source_record_index: int | None = None,
        patient_ref: str | None = None,
        context: dict[str, Any] | None = None,
        requested_by: str | None = None,
        idempotency_key: str | None = None,
    ) -> str:
        assessment_id = str(uuid4())
        with self._connect() as conn:
            if idempotency_key:
                conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", (f"{self.tenant_id}:{idempotency_key}",))
                previous = conn.execute("SELECT id,input_json,patient_ref,context_json FROM assessments WHERE tenant_id=%s AND idempotency_key=%s", (self.tenant_id, idempotency_key)).fetchone()
                if previous:
                    if previous["input_json"] != input_data or previous["patient_ref"] != patient_ref or (previous["context_json"] or {}).get("request_intent") != (context or {}).get("request_intent"):
                        raise IdempotencyConflict("Idempotency-Key đã dùng cho dữ liệu hoặc yêu cầu khác")
                    return str(previous["id"])
            inserted = conn.execute(
                """
                INSERT INTO assessments
                    (id, patient_id, index_time_iso, model_version_id, source,
                     source_filename, source_sha256, source_job_id, source_record_index,
                     input_json, result_json, tenant_id, patient_ref, context_json, requested_by, idempotency_key)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (source_job_id, source_record_index)
                    WHERE source_job_id IS NOT NULL DO NOTHING
                RETURNING id
                """,
                (
                    assessment_id, patient_id, index_time_iso, model_version_id, source,
                    source_filename, source_sha256, source_job_id, source_record_index,
                    Jsonb(input_data), Jsonb(result), self.tenant_id, patient_ref,
                    Jsonb(context) if context else None, requested_by, idempotency_key,
                ),
            ).fetchone()
            if inserted is None:
                existing = conn.execute(
                    "SELECT id FROM assessments WHERE source_job_id = %s AND source_record_index = %s AND tenant_id=%s",
                    (source_job_id, source_record_index, self.tenant_id),
                ).fetchone()
                return str(existing["id"])
            conn.cursor().executemany(
                """
                INSERT INTO assessment_horizons (assessment_id, label, horizon_days, probability)
                VALUES (%s, %s, %s, %s)
                """,
                [
                    (assessment_id, item["label"], item["horizon_days"], item["probability"])
                    for item in result["prediction"]["horizons"]
                ],
            )
        return assessment_id

    def get_assessment(self, assessment_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT a.id, a.patient_id, a.index_time_iso, a.source, a.source_filename,
                       a.source_sha256, a.patient_ref, a.context_json, a.requested_by,
                       a.result_json, a.explanation_json, a.created_at,
                       m.checkpoint_sha256, m.checkpoint_name, m.config_sha256,
                       m.vocab_sha256, m.lab_stats_sha256, m.metadata AS model_metadata,
                       p.status AS publication_status, p.id AS publication_id, p.result_json AS publication_result,
                       p.review_json AS clinician_review
                FROM assessments a JOIN model_versions m ON m.id = a.model_version_id
                LEFT JOIN publications p ON p.assessment_id=a.id AND p.tenant_id=a.tenant_id
                WHERE a.id = %s AND a.tenant_id=%s
                """,
                (UUID(assessment_id), self.tenant_id),
            ).fetchone()
        if row is None:
            return None
        return {
            **row["result_json"],
            "assessment_id": str(row["id"]),
            "source": row["source"],
            "source_filename": row["source_filename"],
            "source_sha256": row["source_sha256"],
            "patient_ref": row["patient_ref"],
            "requested_by": row["requested_by"],
            "context_summary": {key: row["context_json"].get(key) for key in ("context_digest", "time_policy", "warnings")} if row["context_json"] else None,
            "publication": {"status": row["publication_status"] or "unpublished", "publication_id": str(row["publication_id"]) if row["publication_id"] else None, "result": row["publication_result"]},
            "review": row["clinician_review"],
            "created_at": row["created_at"].isoformat(),
            "model": {
                "checkpoint_sha256": row["checkpoint_sha256"],
                "checkpoint_name": row["checkpoint_name"],
                "config_sha256": row["config_sha256"],
                "vocab_sha256": row["vocab_sha256"],
                "lab_stats_sha256": row["lab_stats_sha256"],
                "metadata": row["model_metadata"],
            },
            "explanation": row["explanation_json"] or {"status": "not_requested"},
        }

    def get_assessment_input(self, assessment_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT input_json FROM assessments WHERE id = %s AND tenant_id=%s", (UUID(assessment_id), self.tenant_id)).fetchone()
        return row["input_json"] if row else None

    def save_explanation(self, assessment_id: str, explanation: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE assessments SET explanation_json = %s WHERE id = %s AND tenant_id=%s",
                (Jsonb(explanation), UUID(assessment_id), self.tenant_id),
            )

    def list_patient_assessments(self, patient_id: str, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, patient_id, index_time_iso, source, created_at
                FROM assessments WHERE patient_id = %s AND tenant_id=%s
                ORDER BY created_at DESC LIMIT %s
                """,
                (patient_id, self.tenant_id, limit),
            ).fetchall()
        return [{**row, "id": str(row["id"]), "created_at": row["created_at"].isoformat()} for row in rows]

    def create_job(self, kind: str, payload: dict[str, Any]) -> str:
        job_id = str(uuid4())
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO jobs (id, kind, payload_json,tenant_id) VALUES (%s, %s, %s,%s)",
                (job_id, kind, Jsonb(payload), self.tenant_id),
            )
        return job_id

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, kind, status, result_json, error, attempts, created_at, started_at, finished_at
                FROM jobs WHERE id = %s AND tenant_id=%s
                """,
                (UUID(job_id), self.tenant_id),
            ).fetchone()
        if row is None:
            return None
        return {
            **row,
            "id": str(row["id"]),
            "created_at": row["created_at"].isoformat(),
            "started_at": row["started_at"].isoformat() if row["started_at"] else None,
            "finished_at": row["finished_at"].isoformat() if row["finished_at"] else None,
        }

    def claim_job(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                UPDATE jobs SET status = 'running', started_at = now(), attempts = attempts + 1
                WHERE id = (
                    SELECT id FROM jobs WHERE status = 'queued'
                    ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1
                )
                RETURNING id, kind, payload_json,tenant_id
                """
            ).fetchone()
        return {**row, "id": str(row["id"])} if row else None

    def requeue_interrupted_jobs(self) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET status = 'queued', started_at = NULL WHERE status = 'running'")

    def update_job_progress(self, job_id: str, result: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET result_json = %s WHERE id = %s AND tenant_id=%s", (Jsonb(result), UUID(job_id), self.tenant_id))

    def finish_job(self, job_id: str, result: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs SET status = 'completed', result_json = %s,
                    payload_json = CASE WHEN kind = 'import' THEN '{}'::jsonb ELSE payload_json END,
                    finished_at = now()
                WHERE id = %s AND tenant_id=%s
                """,
                (Jsonb(result), UUID(job_id), self.tenant_id),
            )

    def fail_job(self, job_id: str, error: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs SET status = 'failed', error = %s, finished_at = now()
                WHERE id = %s AND tenant_id=%s
                """,
                (error[:2000], UUID(job_id), self.tenant_id),
            )

    def get_assessment_context(self, assessment_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT context_json FROM assessments WHERE tenant_id=%s AND id=%s", (self.tenant_id, UUID(assessment_id))).fetchone()
        return row["context_json"] if row else None

    def find_assessment_by_key(self, key: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT id FROM assessments WHERE tenant_id=%s AND idempotency_key=%s", (self.tenant_id, key)).fetchone()
        return self.get_assessment(str(row["id"])) if row else None

    def prepare_publication(self, assessment_id: str, patient_ref: str, actor: str, payload: dict, review: dict | None = None) -> dict:
        with self._connect() as conn:
            if not conn.execute("SELECT id FROM assessments WHERE tenant_id=%s AND id=%s", (self.tenant_id, UUID(assessment_id))).fetchone():
                raise ValueError("Assessment không tồn tại trong tenant")
            conn.execute("INSERT INTO publications(id,tenant_id,assessment_id,patient_ref,requested_by,payload_json,review_json) VALUES(%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(tenant_id,assessment_id) DO NOTHING", (UUID(payload["publication_id"]), self.tenant_id, UUID(assessment_id), patient_ref, actor, Jsonb(payload), Jsonb(review) if review is not None else None))
            row = conn.execute("SELECT * FROM publications WHERE tenant_id=%s AND assessment_id=%s", (self.tenant_id, UUID(assessment_id))).fetchone()
            if row["patient_ref"] != patient_ref or (row["status"] != "published" and row["requested_by"] != actor):
                raise ValueError("Đánh giá đã được gắn với bệnh nhân hoặc quyết định lưu khác")
            if review_intent(row["review_json"]) != review_intent(review):
                raise IdempotencyConflict("Nội dung duyệt đã được chốt cho lần lưu này. Hãy tải lại đánh giá và thử lưu với nội dung đã chốt")
            return {**row, "id": str(row["id"])}

    def finish_publication(self, publication_id: str, result: dict | None, error_code: str | None = None) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE publications SET status=%s,result_json=%s,error_code=%s,published_at=CASE WHEN %s THEN now() ELSE published_at END WHERE tenant_id=%s AND id=%s AND status<>'published'", ("published" if result else "failed", Jsonb(result) if result else None, error_code, bool(result), self.tenant_id, UUID(publication_id)))
