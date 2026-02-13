from .base_calculator import StrokeRiskCalculator
from typing import Dict, Any

class BrainCareScoreCalculator(StrokeRiskCalculator):
    """
    Brain Care Score (BCS): Đánh giá toàn diện sức khỏe não bộ.
    Range: 0 - 21 điểm (Càng cao càng tốt).
    """
    def __init__(self):
        super().__init__("Brain_Care_Score")

    def calculate(self, patient_data: Dict[str, Any]) -> float:
        score = 0
        
        # --- 1. PHYSICAL (Thể chất) ---
        # Huyết áp (Systolic)
        sbp = patient_data.get('sbp', 120)
        if sbp < 120: score += 2
        elif sbp < 140: score += 1
        
        # HbA1c (Đường huyết) - Data có Glucose, cần convert hoặc dùng logic tạm
        # MIMIC: Glucose_mean. HbA1c ~ (Glucose_mean + 46.7) / 28.7
        glucose = patient_data.get('glucose_mean', 100)
        hba1c_est = (glucose + 46.7) / 28.7
        if hba1c_est < 5.7: score += 2
        elif hba1c_est < 6.5: score += 1
        
        # Cholesterol (Giả sử Total Chol, data thiếu thì default mức trung bình)
        chol = patient_data.get('cholesterol', 180) 
        if chol < 200: score += 2
        elif chol < 240: score += 1
        
        # BMI
        bmi = patient_data.get('bmi', 25)
        if bmi < 25: score += 2
        elif bmi < 30: score += 1
        
        # --- 2. LIFESTYLE (Lối sống) ---
        # Data MIMIC thường thiếu phần này, ta set default (ví dụ mức trung bình) 
        # hoặc check text notes nếu advanced. Ở đây ta dùng giá trị mặc định thận trọng.
        
        # Dinh dưỡng (Nutrition)
        score += 1 # Default trung bình
        
        # Rượu bia
        score += 2 # Giả sử không uống quá mức (MIMIC ít track chi tiết)
        
        # Hút thuốc (Smoking)
        if patient_data.get('smoker', 0) == 1:
            score += 0
        else: # Không hút hoặc đã bỏ > 5 năm
            score += 2
            
        # Vận động (Physical Activity)
        score += 1 # Default trung bình
        
        # Giấc ngủ (Sleep)
        score += 1 # Default trung bình
        
        # --- 3. SOCIO-EMOTIONAL (Cảm xúc - Xã hội) ---
        # Stress
        score += 1 
        # Quan hệ xã hội
        score += 1
        # Ý nghĩa cuộc sống
        score += 1
        
        return float(score)