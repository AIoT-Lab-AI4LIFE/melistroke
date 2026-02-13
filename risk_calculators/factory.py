from typing import List
from .base_calculator import StrokeRiskCalculator
from .cha2ds2_vasc import CHA2DS2VAScCalculator
from .framingham import FraminghamStrokeCalculator
from .brain_care import BrainCareScoreCalculator

class CalculatorFactory:
    @staticmethod
    def get_all_calculators() -> List[StrokeRiskCalculator]:
        return [
            FraminghamStrokeCalculator(),
            CHA2DS2VAScCalculator(),
            BrainCareScoreCalculator()
        ]