from abc import ABC, abstractmethod
from typing import Dict, Any

class StrokeRiskCalculator(ABC):
    """
    Abstract Base Class cho tất cả các thuật toán tính điểm rủi ro.
    Đảm bảo tính thống nhất về Input/Output.
    """

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def calculate(self, patient_data: Dict[str, Any]) -> float:
        """
        Tính toán điểm rủi ro.
        
        Args:
            patient_data (Dict): Dictionary chứa thông tin bệnh nhân 
                                (e.g., {'age': 65, 'sbp': 140, ...})
        
        Returns:
            float: Điểm số hoặc % rủi ro.
        """
        pass

    def get_name(self) -> str:
        return self.name