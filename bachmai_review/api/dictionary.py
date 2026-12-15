"""Clinical forms. One definition drives PostgreSQL projections, validation and review UI."""

import re
from datetime import datetime
from math import isfinite

VERSION = "1.0"
GROUPS = [
    "Nhân khẩu học",
    "Lượt điều trị và khoa",
    "Chẩn đoán và đột quỵ",
    "Tiền sử và nguy cơ",
    "Hành vi và chức năng",
    "Sinh hiệu và nhân trắc",
    "Thang điểm thần kinh",
    "Triệu chứng",
    "Xét nghiệm",
    "Hình ảnh học",
    "Thăm dò tim mạch",
    "Thuốc",
    "Điều trị và can thiệp",
    "Văn bản lâm sàng",
    "Ra viện và chuyển viện",
    "Theo dõi",
    "Phiếu khảo sát",
]
RQ = [
    "12345",
    "12345",
    "12345",
    "12345",
    "13",
    "13",
    "345",
    "134",
    "13",
    "134",
    "2",
    "124",
    "345",
    "12345",
    "345",
    "5",
    "3",
]
YES = "Có|Không|Chưa rõ|Mâu thuẫn|Không áp dụng"
WHEN = "Trước bệnh|Vào viện|Trước điều trị|Sau điều trị|Trong viện|Ra viện|Theo dõi|Chưa rõ"
DONE = "Đã thực hiện|Không thực hiện|Đã chỉ định|Dự kiến|Chống chỉ định|Đã hủy|Có đề cập|Chưa rõ|Mâu thuẫn"
STROKE = "Nhồi máu não|Xuất huyết não|Xuất huyết dưới nhện|Chưa phân loại|Nhiều mã|Di chứng|TIA|Khác|Chưa rõ"
REL = "Tiên phát có căn cứ|Tái phát riêng biệt|Tiến triển|Chuyển dạng xuất huyết|Chưa rõ|Không áp dụng"
PHASE = (
    "Biến cố mới|Điều trị tiếp|Phục hồi|Tái khám|Chỉ nhắc tiền sử|Chưa rõ|Không áp dụng"
)
DISP = "Chuyển viện|Ra viện|Hẹn tái khám|Ra viện có đơn|Xin ra viện|Xin về nặng|Tử vong tại viện|Tự rời viện|Chưa rõ"
FORMS = {}


def form(kind, group, name, fields, required="", repeat=True):
    items = {}
    for key, spec in fields.items():
        title, typ = spec if isinstance(spec, tuple) else (spec, "text")
        items[key] = {
            "name": title,
            "type": "choice" if "|" in typ else typ,
            "options": typ.split("|") if "|" in typ else [],
            "core": key in required.split(),
        }
    FORMS[kind] = {"group": group, "name": name, "fields": items, "repeat": repeat}


form(
    "encounter_demographics",
    1,
    "Nhân khẩu học",
    {
        "recorded_sex": ("Giới ghi nhận", "Nam|Nữ|Khác|Chưa rõ"),
        "age_at_encounter_years": ("Tuổi khi vào viện", "age"),
        "age_precision": (
            "Độ chính xác tuổi",
            "Đã xác minh|Theo năm sinh|Theo văn bản|Theo nhóm|Chưa rõ",
        ),
        "ethnicity_code": "Dân tộc",
        "residence_province_code": "Tỉnh / thành",
        "occupation_code": "Nghề nghiệp",
        "insurance_category": "Nhóm bảo hiểm",
    },
    "recorded_sex age_at_encounter_years",
    False,
)
form(
    "visit_details",
    2,
    "Thông tin lượt",
    {
        "encounter_type": (
            "Loại lượt",
            "Nội trú|Ngoại trú|Cấp cứu|Điều trị ngày|Phục hồi|Chưa rõ",
        ),
        "admit_time": ("Vào viện", "date"),
        "discharge_time": ("Ra viện", "date"),
        "chief_complaint": "Lý do đến khám",
        "department_code": "Khoa tiếp nhận",
        "out_department": "Khoa kết thúc",
    },
    "encounter_type admit_time discharge_time",
    False,
)
form(
    "care_locations",
    2,
    "Quá trình chuyển khoa",
    {
        "department_code": "Khoa",
        "start_time": ("Bắt đầu", "date"),
        "end_time": ("Kết thúc", "date"),
    },
    "department_code",
)
form(
    "stroke_assessments",
    3,
    "Nhận định tại lượt",
    {
        "acute_stroke_status": (
            "Đột quỵ cấp trong lượt này",
            "Có|Không|Nghi ngờ|Chưa rõ|Mâu thuẫn",
        ),
        "stroke_subtype": ("Thể bệnh ghi nhận", STROKE),
        "prior_stroke_status": ("Tiền sử trước đợt này", YES),
        "prior_stroke_count": ("Số đợt trước", "int"),
        "previous_stroke_date": ("Lần trước gần nhất", "date"),
        "relationship_to_previous_episode": ("Quan hệ với đợt trước", REL),
        "event_phase": ("Giai đoạn điều trị", PHASE),
        "symptom_onset_time": ("Khởi phát triệu chứng", "date"),
        "last_known_well_time": ("Lần cuối còn bình thường", "date"),
        "symptom_discovery_time": ("Phát hiện triệu chứng", "date"),
        "first_medical_contact_time": ("Tiếp xúc y tế đầu", "date"),
        "present_on_arrival": ("Có khi đến viện", YES),
    },
    "acute_stroke_status prior_stroke_status",
    False,
)
form(
    "diagnoses",
    3,
    "Chẩn đoán",
    {
        "code": "Mã chẩn đoán",
        "display": "Tên chẩn đoán",
        "stage": ("Giai đoạn", "Chuyển đến|Vào viện|Ra viện|Khác"),
        "rank": ("Thứ tự", "Chính|Kèm theo"),
    },
    "code",
)
form(
    "stroke_episodes",
    3,
    "Biến cố đột quỵ",
    {
        "event_class": ("Phân loại", "Đột quỵ cấp|TIA|Di chứng|Bệnh cảnh khác|Chưa rõ"),
        "stroke_subtype": ("Thể bệnh", STROKE),
        "verification_status": ("Xác minh", "Đã xác nhận|Nghi ngờ|Đã loại trừ|Chưa rõ"),
        "etiology_classification": "Hệ phân loại nguyên nhân",
        "etiology_category": "Nguyên nhân",
        "symptom_onset_time": ("Khởi phát (có thể chỉ nhập năm)", "date"),
        "onset_lower": ("Cận sớm", "date"),
        "onset_upper": ("Cận muộn", "date"),
        "last_known_well_time": ("Lần cuối còn bình thường", "date"),
        "symptom_discovery_time": ("Phát hiện", "date"),
        "first_medical_contact_time": ("Tiếp xúc y tế đầu", "date"),
        "relationship_to_previous_episode": ("Quan hệ đợt trước", REL),
        "previous_stroke_episode_id": ("Biến cố trước", "episode"),
    },
    "event_class verification_status",
)
form(
    "encounter_episodes",
    3,
    "Liên kết lượt với biến cố",
    {
        "stroke_episode_id": ("Biến cố", "episode"),
        "event_phase": ("Giai đoạn", PHASE),
        "present_on_arrival": ("Có khi đến viện", YES),
    },
    "stroke_episode_id event_phase",
)
form(
    "condition_assessments",
    4,
    "Yếu tố nguy cơ",
    {
        "condition_code": "Bệnh / yếu tố",
        "subject": ("Chủ thể", "Bản thân|Gia đình"),
        "assertion_status": ("Ghi nhận", YES),
        "diagnosis_timing": (
            "Thời điểm phát hiện",
            "Đã biết trước|Mới phát hiện|Chưa rõ",
        ),
        "onset_time": ("Khởi phát", "date"),
        "assessment_time": ("Đánh giá", "date"),
        "treatment_status": "Tình trạng điều trị",
    },
    "condition_code assertion_status",
)
form(
    "lifestyle_assessments",
    5,
    "Hành vi và chức năng",
    {
        "assessment_name": "Nội dung",
        "status_or_response": "Trả lời",
        "quantity": ("Số lượng", "number"),
        "unit": "Đơn vị",
        "reference_period": "Khoảng thời gian",
    },
    "assessment_name status_or_response",
)
form(
    "vital_measurements",
    6,
    "Sinh hiệu / nhân trắc",
    {
        "name": "Chỉ số",
        "value": ("Giá trị", "number"),
        "unit": "Đơn vị",
        "measurement_time": ("Thời điểm đo", "date"),
        "measurement_context": ("Bối cảnh", WHEN),
        "observation_group_id": "Mã nhóm đo",
        "value_origin": ("Nguồn đo", "Ghi nhận|Tính toán|Chưa rõ"),
    },
    "name value",
)
form(
    "neurological_assessments",
    7,
    "Thang điểm",
    {
        "instrument": ("Thang điểm", "NIHSS|GCS|mRS|Barthel"),
        "total_score": ("Tổng điểm", "int"),
        "timepoint": ("Mốc đánh giá", WHEN),
        "assessment_time": ("Giờ đánh giá", "date"),
        "components": "Chi tiết thành phần",
        "stroke_episode_id": ("Biến cố", "episode"),
    },
    "instrument total_score timepoint",
)
form(
    "symptom_assessments",
    8,
    "Triệu chứng",
    {
        "symptom_code": "Triệu chứng",
        "assertion_status": ("Ghi nhận", YES),
        "side": "Bên",
        "onset_time": ("Khởi phát", "date"),
        "timepoint": ("Thời điểm", WHEN),
    },
    "symptom_code assertion_status",
)
form(
    "lab_results",
    9,
    "Xét nghiệm",
    {
        "analyte_name": "Xét nghiệm",
        "specimen_id": "Mã mẫu giả danh",
        "local_code": "Mã xét nghiệm",
        "value_numeric": ("Kết quả số", "number"),
        "value_text": "Kết quả chữ",
        "comparator": "Dấu so sánh",
        "unit": "Đơn vị",
        "reference_range": "Khoảng tham chiếu",
        "specimen_collected_time": ("Lấy mẫu", "date"),
        "result_status": "Trạng thái kết quả",
    },
    "analyte_name",
)
form(
    "imaging_studies",
    10,
    "Chẩn đoán hình ảnh",
    {
        "modality": "Kỹ thuật",
        "report_id": "Mã báo cáo giả danh",
        "acquisition_time": ("Thời điểm chụp", "date"),
        "impression_text": "Kết luận",
    },
    "modality",
)
form(
    "imaging_findings",
    10,
    "Phát hiện hình ảnh",
    {
        "report_id": "Mã báo cáo giả danh",
        "name": "Phát hiện",
        "value_text": "Mô tả",
        "value_numeric": ("Giá trị", "number"),
        "unit": "Đơn vị",
    },
    "name",
)
form(
    "cardiac_investigations",
    11,
    "Thăm dò tim mạch",
    {
        "exam_type": ("Kỹ thuật", "ECG|Holter|Theo dõi nhịp liên tục|Siêu âm tim|Khác"),
        "performed_status": ("Thực hiện", DONE),
        "start_time": ("Bắt đầu", "date"),
        "end_time": ("Kết thúc", "date"),
        "rhythm_interpretation": "Kết luận nhịp",
        "af_detected": ("Rung nhĩ trên thăm dò", YES),
        "atrial_flutter_detected": ("Cuồng nhĩ trên thăm dò", YES),
        "report_id": "Mã báo cáo giả danh",
    },
    "exam_type performed_status",
)
form(
    "medications",
    12,
    "Thuốc",
    {
        "active_ingredient": "Hoạt chất / nhóm",
        "order_id": "Mã y lệnh giả danh",
        "dose": "Liều",
        "dose_unit": "Đơn vị",
        "route": "Đường dùng",
        "medication_context": (
            "Giai đoạn",
            "Trước nhập viện|Trong viện|Ra viện|Chưa rõ",
        ),
        "status": (
            "Tình trạng",
            "Đã kê hoặc dùng|Đã kê|Đang dùng|Không dùng|Khuyến nghị|Chưa rõ|Mâu thuẫn",
        ),
    },
    "active_ingredient status",
)
form(
    "medication_administrations",
    12,
    "Lần dùng thuốc",
    {
        "active_ingredient": "Hoạt chất",
        "order_id": "Mã y lệnh giả danh",
        "dose": "Liều",
        "dose_unit": "Đơn vị",
        "route": "Đường dùng",
        "administration_time": ("Thời gian dùng", "date"),
    },
    "active_ingredient",
)
form(
    "procedures",
    13,
    "Thủ thuật",
    {
        "procedure_name": "Thủ thuật",
        "status": ("Thực hiện", DONE),
        "performing_facility_id": "Cơ sở thực hiện",
        "start_time": ("Bắt đầu", "date"),
        "end_time": ("Kết thúc", "date"),
        "nonperformance_reason": "Lý do không làm",
    },
    "procedure_name status",
)
form(
    "reperfusion_assessments",
    13,
    "Tái tưới máu",
    {
        "procedure_name": ("Phương pháp", "IVT|EVT"),
        "status": ("Thực hiện", DONE),
        "eligibility": ("Đủ điều kiện", YES),
        "nonperformance_reason": "Lý do không làm",
        "performing_facility_id": "Cơ sở thực hiện",
        "needle_time": ("Tiêm thuốc", "date"),
        "puncture_time": ("Chọc mạch", "date"),
        "reperfusion_result": "Kết quả tái tưới máu",
    },
    "procedure_name status",
)
form(
    "clinical_notes",
    14,
    "Ghi chú lâm sàng",
    {
        "note_type": "Loại ghi chú",
        "text": "Nội dung",
        "clinical_time": ("Thời điểm lâm sàng", "date"),
        "authored_time": ("Thời điểm viết", "date"),
        "signed_time": ("Thời điểm ký", "date"),
    },
    "note_type text",
)
form(
    "encounter_outcomes",
    15,
    "Kết thúc điều trị",
    {
        "disposition": ("Hình thức ra viện", DISP),
        "treatment_result": "Kết quả điều trị",
    },
    "disposition",
    False,
)
form(
    "transfers",
    15,
    "Chuyển viện",
    {
        "direction": ("Hướng", "Đến|Đi"),
        "status": ("Có chuyển viện", YES),
        "from_facility_id": "Nơi gửi",
        "to_facility_id": "Nơi nhận",
        "transfer_time": ("Thời điểm", "date"),
        "reason": "Lý do chuyển",
    },
    "direction status",
)
form(
    "vital_status_assessments",
    15,
    "Tình trạng sống",
    {
        "vital_status": ("Tình trạng", "Còn sống|Tử vong|Chưa rõ"),
        "death_time": ("Thời điểm tử vong", "date"),
        "last_verified_alive_time": ("Lần cuối xác nhận còn sống", "date"),
    },
    "vital_status",
)
form(
    "observation_contexts",
    16,
    "Phạm vi theo dõi",
    {
        "outside_facility_events_covered": (
            "Biến cố ngoài viện",
            "Có|Một phần|Không|Chưa rõ",
        ),
        "method": "Phương pháp",
        "period_start_time": ("Từ", "date"),
        "period_end_time": ("Đến", "date"),
    },
    "outside_facility_events_covered",
)
form(
    "follow_ups",
    16,
    "Theo dõi",
    {
        "method": "Phương thức",
        "contact_status": ("Liên hệ", "Thành công|Không trả lời|Mất theo dõi|Chưa rõ"),
        "period_start_time": ("Từ", "date"),
        "period_end_time": ("Đến", "date"),
        "stroke_during_period": (
            "Đột quỵ trong khoảng",
            "Có biến cố|Xác minh không có|Chưa rõ|Không đánh giá",
        ),
        "vital_status_at_assessment": ("Tình trạng sống", "Còn sống|Tử vong|Chưa rõ"),
        "stroke_episode_id": ("Biến cố xác minh", "episode"),
    },
    "contact_status stroke_during_period",
)
form(
    "questionnaire_responses",
    17,
    "Phiếu khảo sát",
    {
        "instrument_name": "Tên phiếu",
        "instrument_version": "Phiên bản",
        "assessment_time": ("Thời điểm", "date"),
        "reference_period": "Khoảng tham chiếu",
        "item_responses": "Câu trả lời theo mục",
    },
    "instrument_name item_responses",
)
for f in FORMS.values():
    f["fields"].update(
        {
            k: {"name": n, "type": "date", "core": False, "options": []}
            for k, n in [
                ("recorded_time", "Ghi vào nguồn"),
                ("available_time", "Có thể sử dụng từ"),
            ]
        }
    )


def valid_date(v):
    if not isinstance(v, str) or not re.fullmatch(
        r"\d{4}(-\d\d(-\d\d([ T]\d\d:\d\d(:\d\d)?(Z|[+-]\d\d:\d\d)?)?)?)?", v
    ):
        return False
    try:
        datetime.fromisoformat(v + {4: "-01-01", 7: "-01"}.get(len(v), ""))
        return True
    except ValueError:
        return False


def validate(kind, key, value):
    field = FORMS[kind]["fields"][key]
    t = field["type"]
    if t in ("int", "number", "age"):
        n = float(value)
        if (
            isinstance(value, bool)
            or not isfinite(n)
            or abs(n) > 1e10
            or (t == "int" and (n < 0 or not n.is_integer()))
            or (t == "age" and not 0 <= n <= 120)
        ):
            raise ValueError
        return int(n) if t == "int" else n
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 16000
        or "\x00" in value
    ):
        raise ValueError
    value = value.strip()
    if t == "choice" and value not in field["options"]:
        raise ValueError
    if t == "date" and not valid_date(value):
        raise ValueError
    return value
