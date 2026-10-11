"""Admission-v3 historical-visit features required by the PhoBERT checkpoint.

These six flags mirror ``tools.build_internal_admission_dataset.target_like_features``.
They are computed only from completed historical visits, never from the index visit.
"""

from __future__ import annotations

import re
import unicodedata


TARGET_PREFIXES = ("I60", "I61", "I62", "I63", "I64")
TIA_PREFIXES = ("G45",)
SEQUELAE_PREFIXES = ("I69", "Z86")
TRAUMA_PREFIXES = ("S06",)
TARGET_TEXT_RE = re.compile(
    r"(đột\s*quỵ|nhồi\s*máu\s*não|xuất\s*huyết\s*não|chảy\s*máu\s*não|"
    r"tai\s*biến\s*mạch\s*máu|stroke|cerebral\s*infarct|intracranial\s*hemorrhage)",
    re.IGNORECASE,
)
NEGATED_TEXT_RE = re.compile(
    r"(không\s*(?:ghi\s*nhận|thấy|có)?\s*(?:tổn\s*thương|nhồi\s*máu|xuất\s*huyết|đột\s*quỵ)|"
    r"chưa\s*(?:phát\s*hiện|ghi\s*nhận|thấy)|loại\s*trừ|theo\s*dõi|"
    r"no\s+(?:acute\s+)?(?:infarct|hemorrhage)|rule\s*out)",
    re.IGNORECASE,
)
FOCAL_TEXT_RE = re.compile(
    r"(liệt\s*nửa\s*người|yếu\s*nửa\s*người|méo\s*miệng|nói\s*khó|thất\s*ngôn|"
    r"hemiparesis|hemiplegia|facial\s*droop|aphasia|dysarthria)",
    re.IGNORECASE,
)


def _folded(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", str(value or "").lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def target_like_features(visit: dict) -> dict[str, float]:
    diagnoses = visit.get("diagnoses_icd") or []
    codes = [str(item.get("code", "")).split(":", 1)[-1].upper().replace(".", "") for item in diagnoses]
    notes = "\n".join(str(value) for value in (visit.get("notes_vi") or {}).values())
    return {
        "target_icd_family": float(any(code.startswith(TARGET_PREFIXES) for code in codes)),
        "prior_or_sequelae_icd": float(any(code.startswith(TIA_PREFIXES + SEQUELAE_PREFIXES) for code in codes)),
        "traumatic_intracranial_hemorrhage": float(any(code.startswith(TRAUMA_PREFIXES) for code in codes)),
        "note_target_mention": float(bool(TARGET_TEXT_RE.search(notes) or TARGET_TEXT_RE.search(_folded(notes)))),
        "note_ruleout_language": float(bool(NEGATED_TEXT_RE.search(notes) or NEGATED_TEXT_RE.search(_folded(notes)))),
        "focal_neuro_symptom": float(bool(FOCAL_TEXT_RE.search(notes) or FOCAL_TEXT_RE.search(_folded(notes)))),
    }
