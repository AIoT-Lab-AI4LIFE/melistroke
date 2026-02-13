from .base_calculator import StrokeRiskCalculator
from typing import Dict, Any

class FraminghamStrokeCalculator(StrokeRiskCalculator):
    """
    Framingham Stroke Risk Profile (FSRP).
    Dự báo nguy cơ đột quỵ trong 10 năm (%).
    """
    def __init__(self):
        super().__init__("Framingham_10y_Risk")

    def calculate(self, patient_data: Dict[str, Any]) -> float:
        # Lấy dữ liệu
        age = patient_data.get('age', 0)
        sex = patient_data.get('gender', 1) # 1: Male, 0: Female
        sbp = patient_data.get('sbp', 120)  # Systolic Mean
        diabetes = patient_data.get('diabetes', 0)
        smoker = patient_data.get('smoker', 0)
        cvd = patient_data.get('cvd', 0)     # Bệnh tim mạch
        afib = patient_data.get('afib', 0)   # Rung nhĩ
        lvh = patient_data.get('lvh', 0)     # Phì đại thất trái (thường thiếu trong data tabular)

        points = 0

        # --- LOGIC CHO NAM (MEN) ---
        if sex == 1:
            # Age
            if 55 <= age <= 56: points += 0
            elif 57 <= age <= 59: points += 1
            elif 60 <= age <= 62: points += 2
            elif 63 <= age <= 65: points += 3
            elif 66 <= age <= 68: points += 4
            elif 69 <= age <= 72: points += 5
            elif 73 <= age <= 75: points += 6
            elif 76 <= age <= 78: points += 7
            elif 79 <= age <= 81: points += 8
            elif 82 <= age <= 84: points += 9
            elif age >= 85: points += 10
            
            # SBP
            if sbp < 120: points += 0
            elif 120 <= sbp <= 129: points += 0 # Trong bảng gốc có thể khác nhẹ, đây là chuẩn hóa
            elif 130 <= sbp <= 139: points += 1
            elif 140 <= sbp <= 159: points += 2
            elif 160 <= sbp <= 199: points += 3
            elif sbp >= 200: points += 4 # Data input có max 300
            
            # Other factors
            if diabetes: points += 2
            if smoker: points += 3
            if cvd: points += 4
            if afib: points += 4
            if lvh: points += 3

        # --- LOGIC CHO NỮ (WOMEN) ---
        else:
            # Age
            if 55 <= age <= 56: points += 0
            elif 57 <= age <= 59: points += 1
            elif 60 <= age <= 62: points += 2
            elif 63 <= age <= 65: points += 3
            elif 66 <= age <= 68: points += 4
            elif 69 <= age <= 72: points += 5
            elif 73 <= age <= 75: points += 6
            elif 76 <= age <= 78: points += 7
            elif 79 <= age <= 81: points += 8
            elif 82 <= age <= 84: points += 9
            elif age >= 85: points += 10
            
            # SBP
            if sbp < 120: points += 0
            elif 120 <= sbp <= 129: points += 1
            elif 130 <= sbp <= 139: points += 2
            elif 140 <= sbp <= 149: points += 3
            elif 150 <= sbp <= 159: points += 4
            elif 160 <= sbp <= 199: points += 5
            elif sbp >= 200: points += 6

            # Other factors
            if diabetes: points += 3
            if smoker: points += 3
            if cvd: points += 2
            if afib: points += 6
            if lvh: points += 4

        # Chuyển đổi điểm số sang xác suất 10 năm (Theo bảng Framingham Stroke Risk)
        # Đây là bảng tra rút gọn (Lookup table approximation)
        risk_dict_men = {1:3, 2:3, 3:4, 4:4, 5:5, 6:5, 7:6, 8:7, 9:8, 10:10, 
                         11:11, 12:13, 13:15, 14:17, 15:20, 16:22, 17:26, 18:29, 19:33, 20:37}
        risk_dict_women = {1:1, 2:1, 3:2, 4:2, 5:2, 6:3, 7:4, 8:4, 9:5, 10:6, 
                           11:8, 12:9, 13:11, 14:13, 15:16, 16:19, 17:23, 18:27, 19:32, 20:37}
        
        # Xử lý giới hạn
        if points < 1: points = 1
        if points > 20: points = 20 # Bảng thường dừng ở >30%, ta cap ở 20 điểm
        
        risk_percent = risk_dict_men.get(points, 3) if sex == 1 else risk_dict_women.get(points, 1)
        
        return float(risk_percent) / 100.0 # Trả về dạng 0.xx