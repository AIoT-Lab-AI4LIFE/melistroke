"""Verify an exported directory offline. Only aggregate counters are printed."""

import gzip
import hashlib
import json
import sys
from pathlib import Path


def validate(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    counts = {}

    def read(name):
        f = folder / (name + ".jsonl.gz")
        meta = manifest["files"][name]
        with f.open("rb") as src:
            assert hashlib.file_digest(src, "sha256").hexdigest() == meta["sha256"]
        n = 0
        with gzip.open(f, "rt") as src:
            for line in src:
                n += 1
                obj = json.loads(line)
                assert not set(obj) & {
                    "username",
                    "doctor",
                    "patientCode",
                    "treatmentCode",
                    "body",
                    "reason",
                    "quote",
                }
                yield obj
        assert n == meta["rows"]
        counts[name] = n

    patients = {p["id"] for p in read("patients")}
    visits = {e["id"]: e["pid"] for e in read("encounters")}
    assert len(visits) == counts["encounters"] and len(patients) == counts["patients"]
    assert set(visits.values()) <= patients
    for name in ("coverage", "pipeline_inputs"):
        for x in read(name):
            assert x["eid"] in visits
    assert counts["coverage"] == 17 * len(visits)
    for item in read("records"):
        assert visits[item["eid"]] == item["pid"]
        for k, f in item["fields"].items():
            assert not k.startswith("task")
            assert not set(f) & {
                "value",
                "reason",
                "quote",
                "display",
                "doctor",
                "source_id",
            }
            if f.get("omitted"):
                assert not set(f) & {"accepted", "suggested", "rule"}
            if f["state"] not in ("added", "confirmed", "corrected", "adjudicated"):
                assert f.get("accepted") is None
    print("Verified", counts)


if __name__ == "__main__":
    validate(Path(sys.argv[1]))
