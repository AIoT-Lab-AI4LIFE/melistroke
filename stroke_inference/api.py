from __future__ import annotations

from contextlib import asynccontextmanager
from hashlib import sha256
from uuid import UUID

from fastapi import FastAPI, File, HTTPException, UploadFile, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .assessment import AssessmentService
from .db import Storage
from .files import FileFormatError, parse_upload
from .metadata import CSV_XLSX_COLUMNS, schema_metadata
from .schemas import BatchResponse, PredictionRequest, PredictionResponse, SchemaResponse
from .service import Predictor, Settings
from .melidata_client import MelidataClient, MelidataError
from .request_context import current_tenant
from .record_api import install_record_routes


def _valid_uuid(value: str) -> str:
    try:
        return str(UUID(value))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="ID phải là UUID hợp lệ") from exc


def create_app(
    settings: Settings | None = None,
    predictor: Predictor | None = None,
    storage: Storage | None = None,
    melidata: MelidataClient | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    melidata = melidata or MelidataClient()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        store = storage or Storage()
        store.initialize()
        engine = predictor or Predictor(settings)
        version_id = store.register_model(engine.manifest())
        application.state.storage = store
        application.state.predictor = engine
        application.state.assessments = AssessmentService(engine, store, version_id)
        application.state.melidata = melidata
        yield

    application = FastAPI(
        title="MELI Stroke Assessment API",
        version="2.0.0",
        description="HACED–PhoBERT internal admission-indexed stroke trial; uncalibrated scores and persistent assessments.",
        lifespan=lifespan,
    )

    @application.exception_handler(MelidataError)
    async def melidata_error(_request: Request, error: MelidataError):
        return JSONResponse(status_code=error.status, content={"detail": str(error), "code": error.code})

    @application.middleware("http")
    async def shared_record_access(request: Request, call_next):
        token = None
        try:
            if melidata.enabled and request.url.path.startswith("/v1/") and request.url.path not in {"/v1/schema", "/v1/melidata/status"} and request.method != "OPTIONS":
                remote = melidata.for_request(request.headers.get("authorization"), request.headers.get("x-tenant-id"))
                access = await run_in_threadpool(remote.access)
                if request.url.path != "/v1/melidata/patients":
                    remote.require_clinical_read(access)
                request.state.melidata, request.state.melidata_access = remote, access
                token = current_tenant.set(access["tenant_id"])
            response = await call_next(request)
            response.headers["Cache-Control"] = "no-store"
            return response
        except MelidataError as error:
            return JSONResponse(status_code=error.status, content={"detail": str(error), "code": error.code}, headers={"Cache-Control": "no-store"})
        finally:
            if token is not None:
                current_tenant.reset(token)
    if settings.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "Authorization", "x-tenant-id", "Idempotency-Key"],
        )

    @application.get("/health/live", tags=["Health"])
    def live():
        return {"status": "ok"}

    @application.get("/health/ready", tags=["Health"])
    def ready():
        if not application.state.storage.healthy():
            raise HTTPException(status_code=503, detail="PostgreSQL không sẵn sàng")
        return {"status": "ready", "model": "haced_internal_admission_phobert", "checkpoint": settings.checkpoint_path.name}

    @application.get("/v1/schema", response_model=SchemaResponse, tags=["Metadata"])
    def schema():
        engine = application.state.predictor
        return {
            "label_keys": engine.horizon_keys,
            "horizons_days": engine.horizons_days,
            "lab_names": engine.lab_names,
            "max_visits_used": engine.max_visits,
            "threshold": settings.threshold,
            "csv_xlsx_columns": [name for name, _ in CSV_XLSX_COLUMNS],
            "file_formats": ["json", "jsonl", "csv", "xlsx"],
            "notes": "Một hàng CSV/XLSX là một visit; notes_vi là tiếng Việt gốc. Lab phải dùng đơn vị chuẩn của model. Điểm đầu ra chưa hiệu chuẩn xác suất.",
            "lab_reference_ranges": application.state.storage.list_reference_ranges(),
            **schema_metadata(engine.lab_names, engine.horizon_keys, engine.horizons_days),
        }

    @application.post("/v1/assessments", status_code=201, tags=["Assessments"])
    async def create_assessment(payload: PredictionRequest):
        try:
            return await run_in_threadpool(application.state.assessments.assess, payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    async def uploaded_records(file: UploadFile) -> tuple[list[dict], str, str]:
        content = await file.read(settings.max_upload_bytes + 1)
        if len(content) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail="File vượt giới hạn dung lượng")
        try:
            records = parse_upload(file.filename or "", content)
        except FileFormatError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if len(records) > settings.max_batch_size:
            raise HTTPException(status_code=413, detail="File vượt giới hạn số bệnh nhân")
        for index, record in enumerate(records):
            try:
                PredictionRequest.model_validate(record)
            except ValidationError as exc:
                details = [{"loc": ["records", index, *error["loc"]], "msg": error["msg"]} for error in exc.errors()]
                raise HTTPException(status_code=422, detail=details) from exc
        filename = (file.filename or "upload").replace("\\", "/").rsplit("/", 1)[-1]
        return records, filename, sha256(content).hexdigest()

    @application.post("/v1/assessments/file", status_code=202, tags=["Assessments"])
    async def create_from_file(file: UploadFile = File(...)):
        records, filename, checksum = await uploaded_records(file)
        job_id = application.state.storage.create_job(
            "import", {"records": records, "filename": filename, "sha256": checksum}
        )
        return {"job_id": job_id, "status": "queued", "total": len(records)}

    @application.get("/v1/assessments/{assessment_id}", tags=["Assessments"])
    def get_assessment(assessment_id: str):
        assessment = application.state.storage.get_assessment(_valid_uuid(assessment_id))
        if assessment is None:
            raise HTTPException(status_code=404, detail="Assessment không tồn tại")
        return assessment

    @application.get("/v1/patients/{patient_id}/assessments", tags=["Assessments"])
    def list_assessments(patient_id: str):
        return {"patient_id": patient_id, "assessments": application.state.storage.list_patient_assessments(patient_id)}

    @application.post("/v1/assessments/{assessment_id}/explanation", tags=["Explanations"])
    def request_explanation(assessment_id: str):
        assessment_id = _valid_uuid(assessment_id)
        assessment = application.state.storage.get_assessment(assessment_id)
        if assessment is None:
            raise HTTPException(status_code=404, detail="Assessment không tồn tại")
        explanation = assessment["explanation"]
        if explanation.get("status") in {"queued", "completed"}:
            return explanation
        job_id = application.state.storage.create_job("explanation", {"assessment_id": assessment_id})
        response = {"status": "queued", "job_id": job_id}
        application.state.storage.save_explanation(assessment_id, response)
        return response

    @application.get("/v1/jobs/{job_id}", tags=["Jobs"])
    def get_job(job_id: str):
        job = application.state.storage.get_job(_valid_uuid(job_id))
        if job is None:
            raise HTTPException(status_code=404, detail="Job không tồn tại")
        return job

    # Stable legacy endpoints call the same durable assessment pipeline.
    @application.post("/v1/predict", response_model=PredictionResponse, tags=["Compatibility"])
    async def predict(payload: PredictionRequest):
        try:
            result = await run_in_threadpool(application.state.assessments.assess, payload, source="legacy_api")
            return result["prediction"]
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.post("/v1/predict/file", response_model=BatchResponse, tags=["Compatibility"])
    async def predict_file(file: UploadFile = File(...)):
        records, filename, checksum = await uploaded_records(file)
        predictions = []
        for record in records:
            try:
                request = PredictionRequest.model_validate(record)
                result = await run_in_threadpool(
                    application.state.assessments.assess,
                    request,
                    source="upload", source_filename=filename, source_sha256=checksum,
                )
                predictions.append(result["prediction"])
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=f"patient_id={record.get('patient_id')}: {exc}") from exc
        return BatchResponse(count=len(predictions), predictions=predictions)

    install_record_routes(application)
    return application


app = create_app()
