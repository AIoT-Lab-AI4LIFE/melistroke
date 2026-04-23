from __future__ import annotations

from .base_calculator import StrokeRiskCalculator
from .brain_care import BrainCareScoreCalculator
from .cha2ds2_vasc import CHA2DS2VAScCalculator
from .framingham import FraminghamStrokeCalculator


class CalculatorFactory:
    _REGISTRY = {
        "framingham": FraminghamStrokeCalculator,
        "cha2ds2_vasc": CHA2DS2VAScCalculator,
        "brain_care": BrainCareScoreCalculator,
    }

    @classmethod
    def create(cls, calculator_type: str) -> StrokeRiskCalculator:
        key = str(calculator_type).strip().lower()
        if key not in cls._REGISTRY:
            supported = ", ".join(sorted(cls._REGISTRY))
            raise ValueError(f"Unsupported calculator '{calculator_type}'. Choose from: {supported}")
        return cls._REGISTRY[key]()

    @classmethod
    def get_all_calculators(cls) -> list[StrokeRiskCalculator]:
        return [builder() for builder in cls._REGISTRY.values()]
