from .base_calculator import StrokeRiskCalculator
from typing import Dict, Any

class CHA2DS2VAScCalculator(StrokeRiskCalculator):
    """
    Thang điểm CHA2DS2-VASc: Dự báo nguy cơ đột quỵ ở bệnh nhân Rung nhĩ.
    Range: 0 - 9 điểm.
    """
    def __init__(self):
        super().__init__("CHA2DS2-VASc")

    def calculate(self, patient_data: Dict[str, Any]) -> float:
        score = 0
        
        # 1. Congestive heart failure (C) - Suy tim
        if patient_data.get('heart_failure', 0):
            score += 1
            
        # 2. Hypertension (H) - Tăng huyết áp
        if patient_data.get('hypertension', 0):
            score += 1
            
        # 3. Age (A2) >= 75
        age = patient_data.get('age', 0)
        if age >= 75:
            score += 2
        
        # 4. Diabetes (D) - Tiểu đường
        if patient_data.get('diabetes', 0):
            score += 1
            
        # 5. Stroke/TIA history (S2) - Tiền sử đột quỵ
        if patient_data.get('history_stroke', 0):
            score += 2
            
        # 6. Vascular disease (V) - Bệnh mạch máu
        if patient_data.get('vascular_disease', 0):
            score += 1
            
        # 7. Age 65-74 (A)
        if 65 <= age <= 74:
            score += 1
            
        # 8. Sex Category (Sc) - Female (Nữ giới thường nguy cơ cao hơn trong thang này)
        # Giả định: gender 1 = Male, 0 = Female (cần map đúng với data)
        # CHA2DS2-VASc cộng 1 điểm cho Nữ.
        gender = patient_data.get('gender', 1) 
        if gender == 0: # Female
            score += 1
            
        return float(score)