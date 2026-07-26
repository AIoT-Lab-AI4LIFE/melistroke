"""Load and normalize the JSONL benchmark used by HACED."""

from __future__ import annotations

import json
from pathlib import Path


CANONICAL_RACE_CATEGORIES = ["WHITE", "BLACK", "ASIAN", "HISPANIC", "OTHER"]


def resolve_patients_path(config: dict) -> Path:
    data_cfg = dict(config.get("data", {}))
    paths_cfg = dict(config.get("paths", {}))
    patients_path = data_cfg.get("patients_jsonl")
    if not patients_path and paths_cfg.get("output"):
        patients_path = str(Path(paths_cfg["output"]) / "patients_multihorizon.jsonl")
    if not patients_path:
        raise ValueError("data.patients_jsonl must be set.")
    path = Path(patients_path)
    if not path.exists():
        raise FileNotFoundError(f"patients_jsonl not found: {path}")
    return path


def resolve_lab_names(config: dict) -> list[str]:
    data_cfg = dict(config.get("data", {}))
    if data_cfg.get("lab_names"):
        return [str(name) for name in data_cfg["lab_names"]]
    return [str(item["name"]) for item in config.get("preprocess", {}).get("lab_items", []) if "name" in item]


def load_icd_vocab(icd_vocab_path: str | None, patients_path: Path) -> dict[str, int]:
    path = Path(icd_vocab_path) if icd_vocab_path else patients_path.with_name("icd_vocab.json")
    if path.exists():
        with path.open() as handle:
            raw = json.load(handle)
        return {str(code): int(index) for code, index in raw.items()}

    counts: dict[str, int] = {}
    with patients_path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            for visit in record.get("input_visits", []):
                for code in visit.get("icd_codes", visit.get("diagnosis_codes", [])) or []:
                    key = str(code).strip()
                    if key:
                        counts[key] = counts.get(key, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    vocab = {code: index for index, (code, _) in enumerate(ranked)}
    try:
        with path.open("w") as handle:
            json.dump(vocab, handle, indent=2)
    except OSError:
        pass
    return vocab


def truncate_visits(visits: list[dict], max_visits: int | None, mode: str) -> list[dict]:
    if max_visits is None or len(visits) <= max_visits:
        return list(visits)
    if mode == "tail":
        return list(visits[-max_visits:])
    if mode == "head":
        return list(visits[:max_visits])
    raise ValueError(f"Unsupported visit truncation mode: {mode}")
