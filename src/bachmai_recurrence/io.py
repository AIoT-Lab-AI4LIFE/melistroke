"""Strict JSON, immutable outputs and explicit temporal precision."""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.bachmai_analysis.cleaning import clean_text, parse_date
from src.bachmai_analysis.pipeline import json_safe

LOCAL_TZ = timezone(timedelta(hours=7))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(
        json.dumps(json_safe(obj), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def write_jsonl(path, rows):
    path = Path(path)
    # Stable gzip headers, independent of output filename and wall clock.
    with path.open("wb") as raw:
        target = (
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
            if path.suffix == ".gz"
            else raw
        )
        try:
            for row in rows:
                target.write(
                    (
                        json.dumps(
                            json_safe(row),
                            ensure_ascii=False,
                            sort_keys=True,
                            allow_nan=False,
                        )
                        + "\n"
                    ).encode("utf-8")
                )
        finally:
            if target is not raw:
                target.close()


def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def time_value(value):
    """Preserve dates as dates, never manufacture midnight observations."""
    text = clean_text(value)
    if not text:
        return {"value": None, "precision": "unknown", "timezone_basis": "unknown"}
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        dt = parse_date(text)
    if dt is None:
        return {
            "value": None,
            "precision": "unknown",
            "timezone_basis": "invalid_source_time",
        }
    if not re.search(r"\d{1,2}:\d{2}", text):
        return {
            "value": dt.date().isoformat(),
            "precision": "day",
            "timezone_basis": "not_applicable",
        }
    basis = "source_offset" if dt.tzinfo is not None else "assumed_Asia/Ho_Chi_Minh"
    return {
        "value": (
            dt.astimezone(LOCAL_TZ) if dt.tzinfo else dt.replace(tzinfo=LOCAL_TZ)
        ).isoformat(),
        "precision": "second" if re.search(r":\d{2}:\d{2}", text) else "minute",
        "timezone_basis": basis,
    }


def instant(value):
    """Only timestamps, not date/month/year values, can establish strict order."""
    if not value or "T" not in value:
        return None
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("Encounter timestamps must declare a timezone")
    return dt


def disjoint_output(output, *protected):
    output = Path(output).resolve()
    for other in protected:
        if other is None:
            continue
        other = Path(other).resolve()
        if output == other or output in other.parents or other in output.parents:
            raise ValueError(
                f"Output must be separate from protected directory: {other}"
            )


@contextmanager
def atomic_directory(output):
    """Publish only after validation; refuse overwrite and concurrent writers."""
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / ("." + output.name + ".lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another process is building this output") from None
        stage = None
        try:
            if output.exists() and (not output.is_dir() or any(output.iterdir())):
                raise ValueError(
                    "Output already exists and is nonempty; use a new version directory"
                )
            stage = Path(
                tempfile.mkdtemp(
                    prefix="." + output.name + ".building-", dir=output.parent
                )
            )
            yield stage
            if output.exists():
                output.rmdir()  # only the empty destination accepted above
            os.replace(stage, output)
        finally:
            if stage is not None and stage.exists():
                shutil.rmtree(stage)
            fcntl.flock(lock, fcntl.LOCK_UN)
