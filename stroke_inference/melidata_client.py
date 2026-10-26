"""HTTP-only boundary to the independently deployed Melidata service."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class MelidataError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code = status, code


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class MelidataSettings:
    base_url: str = ""
    tenant_id: str = "development"
    access_token: str = ""
    client_id: str = "stroke-inference"
    timeout_seconds: float = 30
    max_response_bytes: int = 20 * 1024 * 1024

    @classmethod
    def from_env(cls):
        result = cls(
            base_url=os.environ.get("MELIDATA_BASE_URL", "").rstrip("/"),
            tenant_id=os.environ.get("MELIDATA_TENANT_ID", "development"),
            access_token=os.environ.get("MELIDATA_ACCESS_TOKEN", ""),
            client_id=os.environ.get("MELIDATA_CLIENT_ID", "stroke-inference"),
            timeout_seconds=float(os.environ.get("MELIDATA_TIMEOUT_SECONDS", "30")),
        )
        if result.base_url:
            parsed = urlsplit(result.base_url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
                raise ValueError("MELIDATA_BASE_URL phải là URL HTTP(S) của service, không chứa token/query")
        if not 0 < result.timeout_seconds <= 300:
            raise ValueError("MELIDATA_TIMEOUT_SECONDS phải nằm trong (0,300]")
        return result


class MelidataClient:
    def __init__(self, settings: MelidataSettings | None = None):
        self.settings = settings or MelidataSettings.from_env()

    @property
    def enabled(self):
        return bool(self.settings.base_url)

    def for_request(self, authorization: str | None = None, tenant_id: str | None = None):
        token = authorization or self.settings.access_token
        if token and not token.startswith("Bearer "):
            token = "Bearer " + token
        if "\n" in token or "\r" in token:
            raise MelidataError(401, "invalid-token", "Access token không hợp lệ")
        tenant = tenant_id or self.settings.tenant_id
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", tenant):
            raise MelidataError(400, "invalid-tenant", "Tenant không hợp lệ")
        return MelidataClient(replace(self.settings, access_token=token, tenant_id=tenant))

    def request(self, method: str, path: str, payload: dict | None = None, key: str | None = None):
        if not self.enabled:
            raise MelidataError(503, "melidata-not-configured", "Chưa cấu hình dịch vụ hồ sơ Melidata")
        headers = {"Accept": "application/json, application/fhir+json", "x-tenant-id": self.settings.tenant_id, "x-client-id": self.settings.client_id}
        if self.settings.access_token:
            headers["Authorization"] = self.settings.access_token
        if payload is not None:
            headers["Content-Type"] = "application/json"
        if key:
            headers["Idempotency-Key"] = key
        request = Request(self.settings.base_url + path, data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode() if payload is not None else None, headers=headers, method=method)
        try:
            with build_opener(_NoRedirect()).open(request, timeout=self.settings.timeout_seconds) as response:
                content = response.read(self.settings.max_response_bytes + 1)
            if len(content) > self.settings.max_response_bytes:
                raise MelidataError(413, "melidata-response-too-large", "Dữ liệu hồ sơ vượt giới hạn, cần thu hẹp phạm vi")
            return json.loads(content)
        except HTTPError as exc:
            status = exc.code if exc.code in {400, 401, 403, 404, 409, 412, 413, 422, 429} else 502
            raise MelidataError(status, f"melidata-http-{exc.code}", f"Dịch vụ hồ sơ từ chối yêu cầu (HTTP {exc.code})") from None
        except (URLError, TimeoutError, OSError, json.JSONDecodeError):
            raise MelidataError(502, "melidata-unavailable", "Không thể kết nối hoặc đọc phản hồi từ Melidata") from None

    def access(self):
        access = self.request("GET", "/api/v1/access")
        scopes = access.get("scopes", [])
        if not any(scope == "*" or re.fullmatch(r"(?:user|system)/(?:Patient|\*)\.(?:read|\*)", scope) for scope in scopes):
            raise MelidataError(403, "patient-read-required", "Cần quyền đọc hồ sơ bệnh nhân")
        if access.get("tenant_id") != self.settings.tenant_id:
            raise MelidataError(403, "tenant-mismatch", "Tenant dịch vụ không khớp yêu cầu")
        return access

    @staticmethod
    def require_clinical_read(access):
        """Stored snapshots/trends retain the same source-read requirements after inference."""
        scopes = access.get("scopes", [])
        if "*" in scopes:
            return
        if "record.context.read" not in scopes:
            raise MelidataError(403, "clinical-read-required", "Cần quyền đọc dữ liệu lâm sàng")
        for kind in ("Encounter", "Observation", "Condition", "DocumentReference", "MedicationRequest"):
            if not any(re.fullmatch(rf"(?:user|system)/(?:{kind}|\*)\.(?:read|\*)", scope) for scope in scopes):
                raise MelidataError(403, "clinical-read-required", "Cần đủ quyền đọc dữ liệu nguồn của đánh giá")

    def read(self, reference: str):
        if not re.fullmatch(r"[A-Z][A-Za-z0-9]+/[A-Za-z0-9.-]{1,64}(?:/_history/[1-9]\d*)?", reference):
            raise MelidataError(422, "invalid-reference", "FHIR reference không hợp lệ")
        return self.request("GET", "/fhir/r4/" + reference)

    def patients(self, **filters):
        allowed = {k: v for k, v in filters.items() if k in {"name", "identifier", "_count", "_offset"} and v not in (None, "")}
        return self.request("GET", "/fhir/r4/Patient?" + urlencode(allowed))

    def context(self, patient_ref: str, index_time: str, time_policy: str):
        return self.request("POST", "/api/v1/clinical-contexts", {
            "patient_ref": patient_ref, "index_time": index_time, "time_policy": time_policy,
            "unknown_availability": "exclude",
            "selections": [
                {"resource_type": "Encounter", "statuses": ["finished"]},
                {"resource_type": "Observation", "statuses": ["final", "amended", "corrected"], "categories": ["laboratory", "vital-signs", "social-history", "exam"]},
                {"resource_type": "Condition"},
                {"resource_type": "DocumentReference", "statuses": ["current"]},
                {"resource_type": "MedicationRequest"},
            ],
        })

    def catalog(self):
        return self.request("GET", "/api/v1/catalog/clinical-concepts")

    def publish(self, payload: dict):
        return self.request("POST", "/api/v1/publications", payload, key=payload["publication_id"])
