from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CalculatorResult:
    name: str
    score: float | None
    risk_score: float | None
    default_pred: int | None
    eligible: bool
    scorable: bool
    missing_fields: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    components: dict[str, Any] = field(default_factory=dict)


class StrokeRiskCalculator(ABC):
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def calculate_result(self, patient_data: dict[str, Any]) -> CalculatorResult:
        raise NotImplementedError

    def calculate(self, patient_data: dict[str, Any]) -> float:
        result = self.calculate_result(patient_data)
        return float("nan") if result.score is None else float(result.score)

    def get_name(self) -> str:
        return self.name

    def _result(
        self,
        *,
        score: float | None,
        risk_score: float | None,
        default_pred: int | None = None,
        eligible: bool = True,
        scorable: bool = True,
        missing_fields: list[str] | None = None,
        assumptions: list[str] | None = None,
        components: dict[str, Any] | None = None,
    ) -> CalculatorResult:
        return CalculatorResult(
            name=self.name,
            score=score,
            risk_score=risk_score,
            default_pred=default_pred,
            eligible=eligible,
            scorable=scorable,
            missing_fields=list(missing_fields or []),
            assumptions=list(assumptions or []),
            components=dict(components or {}),
        )
