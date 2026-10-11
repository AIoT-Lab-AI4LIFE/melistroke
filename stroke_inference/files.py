"""Convert uploaded files to the same request shape as POST /v1/predict."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

from openpyxl import load_workbook

from .metadata import CSV_XLSX_COLUMNS


class FileFormatError(ValueError):
    pass


def _json_cell(value: Any, column: str, row_number: int) -> Any:
    if value is None or value == "":
        return [] if column in {"diagnoses_icd", "labs", "medications", "omr"} else {}
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise FileFormatError(f"Hàng {row_number}: cột {column} phải là JSON hợp lệ") from exc


def _from_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    required = {name for name, is_required in CSV_XLSX_COLUMNS if is_required}
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for number, row in enumerate(rows, start=2):
        if not any(value not in (None, "") for value in row.values()):
            continue
        missing = sorted(column for column in required if row.get(column) in (None, ""))
        if missing:
            raise FileFormatError(f"Hàng {number}: thiếu cột {', '.join(missing)}")
        patient_id = str(row["patient_id"])
        index_time = str(row["index_time"])
        key = patient_id, index_time
        group = grouped.setdefault(key, {"patient_id": patient_id, "index_time": index_time, "input_visits": []})
        if any(row.get(key) not in (None, "") for key in ("notes", "notes_discharge", "notes_radiology")):
            raise FileFormatError(f"Hàng {number}: dùng notes_vi/notes_vi_discharge/notes_vi_radiology tiếng Việt gốc")
        notes = _json_cell(row.get("notes_vi"), "notes_vi", number)
        if not isinstance(notes, dict):
            raise FileFormatError(f"Hàng {number}: cột notes_vi phải là JSON object")
        if row.get("notes_vi_discharge") not in (None, ""):
            notes["discharge"] = str(row["notes_vi_discharge"])
        if row.get("notes_vi_radiology") not in (None, ""):
            notes["radiology"] = str(row["notes_vi_radiology"])
        visit = {
            "visit_id": row.get("visit_id"),
            "admit_time": str(row["admit_time"]),
            "discharge_time": str(row["discharge_time"]),
            "demographics": {"age": row["age"], "sex": row["sex"], "race": row.get("race") or "OTHER"},
            "diagnoses_icd": _json_cell(row.get("diagnoses_icd"), "diagnoses_icd", number),
            "labs": _json_cell(row.get("labs"), "labs", number),
            "notes_vi": notes,
            "visit_context": _json_cell(row.get("visit_context"), "visit_context", number),
            "medications": _json_cell(row.get("medications"), "medications", number),
            "omr": _json_cell(row.get("omr"), "omr", number),
            "note_meta": _json_cell(row.get("note_meta"), "note_meta", number),
            "clinical_context": _json_cell(row.get("clinical_context"), "clinical_context", number),
        }
        group["input_visits"].append(visit)
    return list(grouped.values())


def parse_upload(filename: str, content: bytes) -> list[dict[str, Any]]:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".json", ".jsonl", ".csv", ".xlsx"}:
        raise FileFormatError("Chỉ hỗ trợ .json, .jsonl, .csv, .xlsx")
    if suffix == ".xlsx":
        try:
            workbook = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
            sheet = workbook.active
            rows = sheet.iter_rows(values_only=True)
            headers = [str(cell).strip() if cell is not None else "" for cell in next(rows)]
            records = _from_rows([dict(zip(headers, row)) for row in rows])
            workbook.close()
        except (OSError, ValueError, StopIteration, BadZipFile) as exc:
            if isinstance(exc, FileFormatError):
                raise
            raise FileFormatError("XLSX không hợp lệ hoặc không có header") from exc
    else:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise FileFormatError("File phải dùng UTF-8") from exc
        try:
            if suffix == ".csv":
                records = _from_rows(list(csv.DictReader(io.StringIO(text))))
            elif suffix == ".jsonl":
                records = [json.loads(line) for line in text.splitlines() if line.strip()]
            else:
                payload = json.loads(text)
                if isinstance(payload, dict) and "records" in payload:
                    payload = payload["records"]
                records = payload if isinstance(payload, list) else [payload]
        except json.JSONDecodeError as exc:
            raise FileFormatError(f"JSON không hợp lệ: {exc.msg}") from exc
    if not records:
        raise FileFormatError("File không có dữ liệu")
    if not all(isinstance(record, dict) for record in records):
        raise FileFormatError("Mỗi record phải là JSON object")
    return records
