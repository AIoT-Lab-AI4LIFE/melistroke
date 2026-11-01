"""Validate a clinician's review while retaining the immutable model prediction."""
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field


class ReviewedHorizon(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    label: str = Field(min_length=1, max_length=100)
    score: float = Field(ge=0, le=1, strict=True)


class ClinicianReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    horizons: list[ReviewedHorizon] = Field(min_length=1, max_length=50)
    note: str = Field(default="", max_length=4000)


def normalize_review(assessment: dict, review: ClinicianReview | None, actor: str) -> dict | None:
    if review is None:
        return None
    original = assessment["prediction"]["horizons"]
    supplied = {h.label: h.score for h in review.horizons}
    if len(supplied) != len(review.horizons) or set(supplied) != {h["label"] for h in original}:
        raise ValueError("Kết quả duyệt phải có đúng các horizon của đánh giá AI, mỗi horizon một lần")
    horizons = [{
        "label": h["label"], "horizon_days": h["horizon_days"], "end_time": h["end_time"],
        "ai_score": h["probability"], "score": supplied[h["label"]],
        "predicted": supplied[h["label"]] >= assessment["prediction"]["threshold"],
    } for h in original]
    modified = any(h["score"] != h["ai_score"] for h in horizons)
    note = review.note.strip()
    if modified and not note:
        raise ValueError("Cần ghi nhận xét hoặc lý do khi hiệu chỉnh điểm AI")
    return {"horizons": horizons, "note": note, "modified": modified,
            "reviewed_by": actor, "reviewed_at": datetime.now(timezone.utc).isoformat()}


def review_intent(review: dict | None) -> dict | None:
    """Server timestamps/actor are not client input; retries compare the approved values."""
    return {key: value for key, value in review.items() if key not in {"reviewed_at", "reviewed_by"}} if review else None
