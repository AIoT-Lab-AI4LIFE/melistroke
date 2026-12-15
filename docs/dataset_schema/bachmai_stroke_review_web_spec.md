# Đặc tả web rà soát dữ liệu đột quỵ Bạch Mai

**Phiên bản thiết kế 1.0 · 15/12/2026 · Phạm vi đã chốt cho nhóm nghiên cứu**

Website giúp bác sĩ đọc hồ sơ theo chiều dọc, đối chiếu từng thông tin với bằng chứng, xác nhận hoặc sửa dữ liệu và bổ sung những gì chỉ tra được trên hệ thống bệnh viện (HIS). Đầu ra là **dữ liệu lâm sàng có nguồn, thời điểm và lịch sử xác minh** để trả lời năm câu hỏi của GS. David Sibbritt.

| Quyết định | Thiết kế v1 |
|---|---|
| Đơn vị làm việc | Mở một bệnh nhân, chọn lượt điều trị, duyệt từng trường hoặc từng lần đo. Biến cố đột quỵ có dòng thời gian riêng. |
| Phạm vi | Toàn bộ hồ sơ đã khử định danh của BN1–BN4 và các bản ghi bổ sung. Cờ ưu tiên giúp điều hướng, mọi hồ sơ đều có thể duyệt. |
| Người dùng | Một loại tài khoản trên web là **bác sĩ**. Ai đọc lần đầu, đọc độc lập hay kết luận hội ý do phân công từng hồ sơ. |
| Màn hình | Danh sách rà soát và chi tiết bệnh nhân. Thêm bản ghi, hội ý và xem lịch sử ngay trong hai màn hình này. |
| Dữ liệu dùng lại | Lưu sự kiện, thời điểm, nhận định lâm sàng và mức độ quan sát. Nhóm nghiên cứu dựng cohort và tính nhãn bên ngoài web khi đã chốt câu hỏi. |
| Kỹ thuật | React, TypeScript, Vite, Ant Design. Một backend FastAPI với Pydantic, SQLAlchemy, Alembic và PostgreSQL. |

V1 không nhập, lưu, hiển thị hay xuất nhãn của các thí nghiệm AI. Không có giao diện huấn luyện, dự báo, lập báo cáo bài báo, gọi LLM trực tuyến, quản lý bệnh viện hoặc ghi ngược vào HIS. Các bộ dữ liệu thử nghiệm hiện có giữ nguyên.

## 1. Dữ liệu cần thu cho nghiên cứu

Các câu hỏi dưới đây quyết định trường nào cần thu và khi nào nên nhắc bác sĩ kiểm tra. Mỗi câu hỏi có một bộ lọc lưu sẵn dùng chung dữ liệu. Khi sửa tuổi ở một lượt, mọi màn hình liên quan đến lượt đó đều đọc cùng kết quả.

| Câu hỏi | Bằng chứng cần xác minh | Điều cần giữ riêng khi phân tích |
|---|---|---|
| RQ1 · Khác biệt giữa nhồi máu não, xuất huyết não và xuất huyết dưới nhện | Thể bệnh, hình ảnh, tuổi, giới, chiều cao, cân nặng, BMI, huyết áp, tiền sử và điều trị yếu tố nguy cơ | Huyết áp trong đợt cấp và tiền sử tăng huyết áp. Số đo gốc và giá trị tính toán. |
| RQ2 · Khác biệt ghi nhận rung nhĩ theo giới và tuổi | Rung nhĩ, cuồng nhĩ, thời điểm phát hiện, ECG, Holter, theo dõi nhịp liên tục, siêu âm tim và thời lượng | Đã biết trước nhập viện, mới phát hiện trong viện, chưa rõ thời điểm. Tách đã làm thăm dò, kết quả và chưa có bản xuất. |
| RQ3 · Đặc điểm đột quỵ ở người trẻ | Tuổi khi vào viện, độ chính xác, thể bệnh, nguyên nhân, bất thường mạch, yếu tố nguy cơ, mức độ nặng, điều trị và ra viện | Giữ tuổi thực có để phân biệt dưới 18, 18–49, từ 50 trở lên và chưa rõ. Không đóng cứng nhóm tuổi vào hồ sơ. |
| RQ4 · Đường đi và điều trị tái tưới máu | Khởi phát, lần cuối còn bình thường, phát hiện triệu chứng, chuyển đến, NIHSS, hình ảnh, tắc mạch, tiêu sợi huyết (IVT), lấy huyết khối (EVT), thời điểm và nơi thực hiện | Tách chỉ định, đủ điều kiện, đã thực hiện và lý do không thực hiện. Một người có thể nhận cả IVT và EVT tại hai nơi. |
| RQ5 · Chuyển viện và chăm sóc tiếp theo | Cơ sở gửi, nơi nhận, lý do, khoa, thời điểm, tình trạng khi chuyển, kết quả và nguồn theo dõi | Tách chuyển khoa, chuyển viện, xin về nặng, tử vong tại viện và kết quả sau chuyển viện. |

**Giới hạn dữ liệu.** Muốn đánh giá độ bao phủ ca bệnh cần thêm tổng số ca đủ tiêu chí theo tháng, khoa và thể bệnh từ bệnh viện. Công suất giường bệnh, khả năng tiếp cận dịch vụ và biến cố ngoài viện cần nguồn tương ứng. Việc duyệt xong hồ sơ không tự cung cấp các mẫu số này.

## 2. Luồng công việc của bác sĩ

### 2.1. Danh sách rà soát

Sau đăng nhập, mở **Việc của tôi**. Các tab còn lại là **Tất cả hồ sơ**, **Cần hội ý** và **Đã duyệt**. Danh sách mặc định mỗi hàng là một bệnh nhân, mở rộng ra các lượt. Cho phép chuyển sang mỗi hàng một lượt khi rà soát cùng một trường trên nhiều hồ sơ. Luôn ghi đơn vị cạnh tổng số.

- Tìm theo mã nghiên cứu hoặc mã lượt giả danh. Lọc theo đợt nguồn kể cả lượt có nhiều nguồn, khoảng ngày, loại lượt, nhóm trường, lý do cảnh báo, tiến độ và người đang xử lý.
- Bộ lọc nhanh gồm năm câu hỏi ở mục 1, **Biến cố và tiền sử**, **Cần đối chiếu HIS**, **Có bản nguồn mới** và **Chưa duyệt**. Giữ cả ca chưa rõ trong phạm vi liên quan. Ví dụ, lọc RQ2 phải tìm được hồ sơ chưa có kết luận rung nhĩ và hồ sơ có thăm dò nhưng chưa rõ kết quả.
- Hiển thị mã nghiên cứu, giới ghi nhận, số lượt, ngày lượt đang xét, tuổi tại lượt đó, vấn đề cần xem, số trường đã duyệt trên số trường áp dụng và trạng thái. Sắp xếp mặc định theo mức chú ý cao nhất rồi theo ngày và mã lượt ổn định.
- Chọn **Nhận rà soát** hoặc **Tiếp tục**. Ghi nhận người đang làm để tránh trùng công việc. Sau khi chuyển ca, giữ bộ lọc, vị trí cuộn và thứ tự danh sách. Ca không có cảnh báo vẫn xuất hiện trong **Tất cả hồ sơ**.

### 2.2. Chi tiết bệnh nhân

Đây là màn hình sử dụng thường xuyên nhất. Ưu tiên máy tính để bàn, giao diện tiếng Việt, tên biến kỹ thuật chỉ hiện khi mở chi tiết nguồn.

```text
‹ Danh sách      NC-DEMO     Nữ     3 lượt điều trị     2 biến cố     + Bổ sung
Lượt điều trị    06/08/2023 ─── [20/04/2025 · Nội trú] ─── 21/06/2025
Biến cố          Đợt A           Đợt B ─────────────────── Theo dõi B

Thông tin cần duyệt                     Hồ sơ đối chiếu
[Tất cả] [Cần chú ý] [Chưa duyệt]       [Bằng chứng] [JSON gốc] [So sánh] [Lịch sử]
▸ Hành chính và lượt điều trị   1       Bản A · Chẩn đoán kèm
▾ Tim mạch                      2       I48
  ! Rung nhĩ        Cần đối chiếu       Bản B · Chẩn đoán kèm
  ? Cuồng nhĩ       Chưa rõ             I48.3
  ✓ Điện tâm đồ     Đã thực hiện        Bản B · Kết quả điện tâm đồ
▸ Điều trị và ra viện           1       Ghi nhận cuồng nhĩ điển hình.

Nhận định [Chưa chọn ▾]    Căn cứ [Chọn nguồn ▾]    [Thêm ghi chú]
[Xác nhận] [Sửa] [Vẫn chưa rõ] [Chờ đối chiếu] [Cần hội ý]   [Trường tiếp theo]
```

*Ví dụ giả lập. Các số cạnh nhóm là số mục cần chú ý, không phải số bệnh.*

1. **Thanh trên cố định** giữ mã bệnh nhân, lượt đang mở, tuổi tại lượt, khoa, trạng thái lưu và hai dòng thời gian. Chọn một biến cố để làm nổi các lượt liên quan. Biến cố chỉ biết năm hiển thị đúng năm, biến cố chưa biết ngày nằm trong nhóm riêng.
2. **Bên trái, khoảng 55% chiều rộng** là các nhóm có thể thu gọn. Mỗi hàng hiển thị tên lâm sàng, giá trị, đơn vị, thời điểm, nguồn và trạng thái duyệt. Trường lặp hiện từng lần đo hoặc lần làm thủ thuật. Chọn hàng sẽ mở trình sửa ngay tại chỗ.
3. **Bên phải, khoảng 45%** mặc định hiện đoạn bằng chứng cùng ngữ cảnh và trường nguồn. Tô sáng đoạn tương ứng, hiển thị cả bằng chứng trái chiều. Chọn trích đoạn để nhảy đến đúng vị trí trong JSON. Nếu chỉ liên kết được đến trường, tô sáng cả trường và ghi rõ độ chính xác.
4. **JSON gốc** chỉ đọc, có tìm kiếm, thu gọn, xuống dòng và chọn bản nguồn theo đợt, tệp giả danh, vị trí trong tệp. **So sánh** đặt hai bản cạnh nhau, mặc định chỉ hiện khóa khác nhau, phân biệt khóa vắng, giá trị trống và giá trị thực. **Lịch sử** hiển thị giá trị cũ, mới, người sửa, nguồn, thời điểm và lý do.
5. **Thanh thao tác** luôn cho biết đang sửa trường nào, thuộc lượt hay biến cố nào. Chưa chọn sẵn nhận định của bác sĩ. **Xác nhận** chấp nhận đúng gợi ý đang hiện sau khi chọn căn cứ. **Sửa** mở ô nhập đúng kiểu dữ liệu, hỗ trợ điền trường trống. Khi màn hình hẹp, chuyển qua lại giữa biểu mẫu và bằng chứng mà vẫn giữ đúng trường, vị trí và bản nháp.

### 2.3. Cách làm nổi bật trường đáng rà soát

Mỗi cờ gắn với **đúng trường và bản ghi**, có biểu tượng, chữ, lý do, nguồn liên quan và hành động. Màu chỉ hỗ trợ nhận biết. Đây là ưu tiên kiểm tra dữ liệu, không biểu thị mức độ nặng của bệnh.

| Dấu hiệu | Khi nào xuất hiện | Ví dụ lời nhắc và hành động |
|---|---|---|
| **! Mâu thuẫn** · đỏ | Hai nguồn không nhất quán, thời gian bất hợp lý hoặc liên kết biến cố chưa nhất quán | “Tuổi trong tóm tắt khác tuổi tính từ năm sinh” → mở hai nguồn và nhập tuổi tại lượt đã xác minh. |
| **? Cần làm rõ** · vàng | Có dấu hiệu nhưng thiếu ngữ cảnh hoặc thiếu biến quan trọng có thể kiểm chứng | “Có NIHSS 8, chưa rõ thời điểm” → chọn mốc đánh giá hoặc giữ chưa rõ. |
| **↻ Có thay đổi** · xanh lam | Bản nguồn mới thay đổi bằng chứng đã duyệt hoặc bác sĩ bổ sung dữ liệu liên quan | “Bản mới có thêm kết quả ECG” → xem khác biệt, giữ hoặc sửa nhận định. |
| **○ Chưa duyệt** · trung tính | Chưa có quyết định, kể cả khi rule hoặc LLM đã điền giá trị | “Gợi ý từ mã chẩn đoán” → xem căn cứ và xác nhận. |
| **✓ Đã duyệt** · xanh lục | Đã có quyết định còn hiệu lực | Hiện rõ “Đã xác nhận”, “Đã sửa” hoặc “Đã xem, vẫn chưa rõ”. |

**Quy tắc hiển thị và đóng cờ**

- Ưu tiên mâu thuẫn, thay đổi sau duyệt, cần làm rõ, rồi chưa duyệt. Nếu có nhiều cờ, hiện lý do ưu tiên và số lý do còn lại. Bấm vào số để xem tất cả. Đếm theo trường duy nhất ở cấp nhóm.
- Chỉ nhắc khi trường phù hợp với ngữ cảnh. Ví dụ, nhắc nơi nhận khi có chuyển viện, mốc thực hiện khi đã dùng IVT, mốc đọc khi có điểm NIHSS. Không tô vàng toàn bộ những xét nghiệm chưa được xuất.
- Nhắc khi có mã hoặc văn bản chưa phân biệt rung nhĩ và cuồng nhĩ, khi nghi cùng biến cố qua nhiều lượt, khi tiền sử và kết luận tiên phát mâu thuẫn, hoặc khi chưa rõ cơ sở thực hiện can thiệp. Gợi ý từ LLM có nhãn nguồn riêng, không tự làm tăng mức ưu tiên.
- Chọn **Vẫn chưa rõ** kèm lý do để kết thúc việc kiểm tra trường nếu đã tra cứu hết nguồn hiện có. Nếu còn chờ tra HIS, chọn **Chờ đối chiếu**. Nếu bất đồng, chọn **Cần hội ý**. Chỉ hai trạng thái sau còn nằm trong hàng đợi.
- Sau khi giải quyết, giữ lịch sử cờ. Chỉ mở lại trường bị ảnh hưởng khi bằng chứng hoặc quan hệ liên quan thay đổi. Bản sao giống hệt hoặc thay đổi trường không liên quan không làm mất công đã duyệt.

### 2.4. Sửa, bổ sung và thẩm định

**Duyệt có gợi ý** là mặc định. Bác sĩ xem đề xuất và nguồn, xác nhận hoặc sửa, chọn căn cứ rồi lưu. Sửa, bổ sung, bác bỏ, giữ chưa rõ và mở lại phải có lý do ngắn. Có thể dùng danh mục lý do kèm ghi chú tùy chọn. Căn cứ có thể là đoạn JSON, mã bệnh, tài liệu ngoài đã xác minh hoặc HIS. Khi tra HIS, ghi loại tài liệu, mốc lâm sàng, nguồn và ngày tra cứu, không sao chép định danh cá nhân.

**Đọc độc lập** dùng cho mẫu đánh giá phương pháp trích xuất. Hai bác sĩ khác nhau đọc cùng phiên bản nguồn. Trước khi nộp, API chỉ trả dữ liệu nguồn được phép, biểu mẫu trống và chỉ dẫn trung tính. Ẩn gợi ý, đoạn tô sáng theo kết luận máy, bất đồng, lịch sử nhận định và câu trả lời của người khác, kể cả trong tìm kiếm và bộ đếm. Đóng băng từng lần nộp. Nếu hai người đồng thuận thì chốt, nếu khác thì giao một bác sĩ thứ ba kết luận hoặc giữ chưa rõ. Nêu rõ nguồn được phép trong từng đợt đọc để phân biệt đánh giá trích xuất từ JSON với xác minh bổ sung bằng HIS.

**Bổ sung** cho phép thêm bệnh nhân, lượt khám, biến cố trước đây, liên kết, lần đo, kết quả, điều trị hoặc theo dõi. Tìm trùng theo mã giả danh trước khi tạo. Nếu chưa có mã, cấp UUID nội bộ, đánh dấu chờ đối soát. Không tự gộp theo tuổi, giới hoặc ngày. Cho phép ghi nhận biến cố ở bệnh viện khác chỉ biết năm mà không tạo lượt khám giả. Nếu nhập sai, đánh dấu hủy có lý do và giữ lịch sử.

**Hoàn thành** tính theo phạm vi được giao. Mẫu số là các trường áp dụng theo phiên bản biểu mẫu, kể cả trường cần xác minh đang thiếu. Tử số là các trường đã có quyết định còn hiệu lực, gồm cả đã duyệt vẫn chưa rõ. Tách riêng số trường xác định được giá trị và số trường vẫn chưa rõ. Trường không áp dụng có lý do, loại khỏi mẫu số và đếm riêng. Nếu mẫu số bằng 0, hiện “Không áp dụng”. Hoàn thành một nhóm không làm các nhóm khác thành đã duyệt. Không có nút xác nhận toàn bộ bệnh án.

## 3. Mô hình dữ liệu lâm sàng

### 3.1. Bệnh nhân, lượt điều trị và biến cố

```mermaid
erDiagram
    PATIENTS ||--o{ ENCOUNTERS : has
    PATIENTS ||--o{ STROKE_EPISODES : experiences
    ENCOUNTERS ||--o{ ENCOUNTER_EPISODES : links
    STROKE_EPISODES ||--o{ ENCOUNTER_EPISODES : links
    ENCOUNTERS ||--o{ SOURCE_RECORDS : contains
    ENCOUNTERS ||--o{ STROKE_ASSESSMENTS : records
    PATIENTS ||--o{ FOLLOW_UPS : has
    FOLLOW_UPS ||--o{ FOLLOW_UP_EPISODES : verifies
    STROKE_EPISODES ||--o{ FOLLOW_UP_EPISODES : referenced
```

- **Bệnh nhân** có mã nghiên cứu ổn định. Nguồn BN1–BN3 cho biết người bệnh đã từng hoặc đang có đột quỵ theo phạm vi thu thập. BN4 là nguồn hỗn hợp. Thông tin này không xác định thời điểm, tiền sử trước một lượt cụ thể hay bản chất của từng lượt.
- **Lượt điều trị** lưu lý do khám, tình trạng cấp trong lượt và thông tin biết tại thời điểm đó. Cùng một lượt có thể liên quan biến cố cũ và biến cố mới. Chuyển khoa trong cùng lượt có lịch sử địa điểm riêng.
- **Biến cố** lưu nhận định về một đợt bệnh, quan hệ với biến cố trước và căn cứ. Các lượt cấp cứu, điều trị tiếp, phục hồi và tái khám có thể cùng tham chiếu một biến cố. Không tạo đợt mới chỉ vì thay mã lượt hoặc qua một số ngày nhất định.
- **Theo dõi** lưu lần liên hệ, khoảng thời gian thật sự được xác minh và biến cố nếu có. Phân biệt “đã xác minh không xảy ra trong khoảng này”, “không được hỏi”, “không liên hệ được” và “chưa rõ”. Một lần quay lại viện không chứng minh toàn bộ khoảng giữa hai lần được theo dõi.

### 3.2. Các nhóm trên giao diện và bảng PostgreSQL

Dùng [schema lượt điều trị đã thống nhất](bachmai_longitudinal_encounter_descriptive.json) làm từ điển trao đổi. Bảng dưới chốt các nhóm, đơn vị lưu và khóa nghiệp vụ chính của web. Dấu `*` trong cột nhóm biểu thị có thể có nhiều bản ghi. Mỗi bản ghi lặp có UUID riêng. Không dùng số thứ tự trong mảng để nhận diện bản ghi sau chỉnh sửa.

| Nhóm | Bảng trong schema `clinical` | Trường chính |
|---|---|---|
| 01 · Nhân khẩu học | `patients`, `encounter_demographics` | `patient_id`, `patient_code`, `recorded_sex`, `age_at_encounter_years`, `age_precision`, `ethnicity_code`, `residence_province_code`, `occupation_code`, `insurance_category` |
| 02 · Lượt điều trị và khoa* | `encounters`, `care_locations` | `encounter_id`, `patient_id`, `encounter_type`, `admit_time`, `discharge_time`, `chief_complaint`, `department_code`, `start_time`, `end_time` |
| 03 · Chẩn đoán và đột quỵ* | `diagnoses`, `stroke_assessments`, `stroke_episodes`, `encounter_episodes` | Mã, tên, giai đoạn chẩn đoán, tình trạng cấp, thể bệnh, căn nguyên, khởi phát, tiền sử và quan hệ giữa các đợt theo mục 3.3 |
| 04 · Tiền sử và yếu tố nguy cơ* | `condition_assessments` | `condition_code`, `subject`, `assertion_status`, `diagnosis_timing`, `onset_time`, `assessment_time`, `treatment_status`. Tách bệnh cá nhân và gia đình. |
| 05 · Hành vi và chức năng* | `lifestyle_assessments` | `assessment_name`, `status_or_response`, `quantity`, `unit`, `reference_period`. Gồm thuốc lá, rượu, vận động, sinh hoạt và hỗ trợ xã hội. |
| 06 · Sinh hiệu và nhân trắc* | `vital_measurements` | `observation_group_id`, `name`, `value`, `unit`, `measurement_time`, `measurement_context`, `value_origin`. Ghép hai trị số huyết áp cùng lần đo. |
| 07 · Thang điểm thần kinh* | `neurological_assessments` | `instrument`, `total_score`, `components`, `assessment_time`, `timepoint`, `stroke_episode_id`. Gồm NIHSS, GCS, mRS và Barthel. |
| 08 · Triệu chứng* | `symptom_assessments` | `symptom_code`, `assertion_status`, `side`, `onset_time`, `timepoint`. Có thể ghi nhận dấu âm tính rõ. |
| 09 · Xét nghiệm* | `lab_results` | `specimen_id`, `analyte_name`, `local_code`, `value_numeric`, `value_text`, `comparator`, `unit`, `reference_range`, `specimen_collected_time`, `result_status` |
| 10 · Hình ảnh học* | `imaging_studies`, `imaging_findings` | `report_id`, `modality`, `acquisition_time`, `impression_text`, `name`, `value_text`, `value_numeric`, `unit`. Ghi vị trí, bên, cấp/cũ, tổn thương mạch, tắc mạch lớn, ASPECTS nếu có. |
| 11 · Thăm dò tim mạch* | `cardiac_investigations` | `exam_type`, `performed_status`, `start_time`, `end_time`, `rhythm_interpretation`, `af_detected`, `atrial_flutter_detected`, `report_id`. Siêu âm tim liên kết báo cáo hình ảnh cùng mã. |
| 12 · Thuốc* | `medications`, `medication_administrations` | `order_id`, `active_ingredient`, `dose`, `dose_unit`, `route`, `medication_context`, `status`, `administration_time`. Tách thuốc dùng trước vào viện, y lệnh, lần dùng và đơn ra viện. |
| 13 · Điều trị và can thiệp* | `procedures`, `reperfusion_assessments` | `procedure_name`, `status`, `eligibility`, `nonperformance_reason`, `performing_facility_id`, `needle_time`, `puncture_time`, `reperfusion_result` |
| 14 · Văn bản lâm sàng* | `clinical_notes` | `note_type`, `text`, `clinical_time`, `authored_time`, `signed_time`, `record_version`. Lưu bản gốc đã khử định danh và tách ghi chú bổ sung. |
| 15 · Ra viện và chuyển viện* | `encounter_outcomes`, `transfers`, `vital_status_assessments` | `disposition`, `direction`, `from_facility_id`, `to_facility_id`, `transfer_time`, `reason`, `vital_status`, `death_time`, `last_verified_alive_time` |
| 16 · Theo dõi* | `observation_contexts`, `follow_ups`, `follow_up_episodes` | `method`, `contact_status`, `period_start_time`, `period_end_time`, `stroke_during_period`, `outside_facility_events_covered`, `vital_status_at_assessment` |
| 17 · Phiếu khảo sát* | `questionnaire_responses` | `instrument_name`, `instrument_version`, `assessment_time`, `reference_period`, `item_responses`. Chỉ hiện khi có phiếu thật. V1 chưa tổ chức phát phiếu. |

### 3.3. Nhận định về đột quỵ

| Cấp | Trường | Giá trị và quy tắc |
|---|---|---|
| Lượt | `acute_stroke_status` | Có, không, nghi ngờ, chưa rõ hoặc mâu thuẫn. Tách khỏi câu hỏi đây có phải biến cố mới. |
| Lượt | `prior_stroke_status`, `prior_stroke_count` | Tiền sử trước đợt đang xét. Số lần chỉ ghi khi biết. Không suy ra số 0 từ hồ sơ im lặng. |
| Biến cố | `event_class`, `verification_status`, `stroke_subtype` | Tách đột quỵ cấp, cơn thiếu máu não thoáng qua, di chứng, bệnh cảnh khác và chưa rõ. Ghi mức xác minh và thể bệnh riêng. |
| Biến cố | `etiology_classification`, `etiology_category` | Giữ đúng hệ phân loại và kết luận có nguồn. |
| Biến cố | `symptom_onset_time`, `last_known_well_time`, `symptom_discovery_time`, `first_medical_contact_time` | Giữ riêng từng mốc, độ chính xác và khoảng thời gian nếu có. |
| Biến cố | `relationship_to_previous_episode`, `previous_stroke_episode_id` | Tiên phát có căn cứ, tái phát là đợt riêng, tiến triển, chuyển dạng xuất huyết, chưa rõ hoặc không áp dụng. Có thể biết tái phát dù chưa có mã đợt trước. |
| Liên kết lượt–biến cố | `event_phase`, `present_on_arrival` | Đợt mới, tiếp tục điều trị, phục hồi, tái khám, chỉ nhắc tiền sử hoặc chưa rõ. Ghi riêng biến cố đã có khi đến viện hay xảy ra trong viện. |

Một bệnh nhân có đợt cũ, lần này đến vì chóng mặt và được xác minh không có đột quỵ cấp sẽ giữ cả tiền sử dương tính và kết luận cấp âm tính. Không phát sinh biến cố mới. Nếu sau đó bổ sung được biến cố trước một đợt từng được xác nhận tiên phát, mở lại nhận định liên quan để bác sĩ xem xét. Không tự đổi kết luận đã ký.

### 3.4. Quy ước dữ liệu dùng chung

- **Giá trị** dùng cột có kiểu rõ ràng, giữ cả mã và đơn vị gốc. Với tình trạng bệnh, tách `present`, `absent`, `unknown`, `conflicting`, `not_applicable`. Chỉ dùng `absent` khi có căn cứ phủ định. Trường số thiếu để NULL kèm lý do. Với nhóm dữ liệu, lưu `capture_status` theo schema nguồn để phân biệt chưa thu thập, chưa xuất, xuất một phần, đầy đủ theo nguồn và chưa rõ.
- **Thời gian** tách lúc xảy ra hoặc đo, lúc ghi vào nguồn (`recorded_time`), lúc phiên bản đó sẵn sàng cho người dùng (`available_time`) và lúc bác sĩ nghiên cứu duyệt (`reviewed_at`). Giữ độ chính xác, múi giờ nếu biết và cận thời gian khi cần. Không thêm ngày, giờ giả, không dùng ngày duyệt làm ngày có thông tin trong quá khứ.
- **Giá trị dẫn xuất** như BMI tính lại, thời gian nằm viện, khoảng cách giữa hai lần điều trị và thời gian từ vào viện đến can thiệp được tính từ mốc đủ chính xác. Chỉ sửa dữ liệu đầu vào, giữ riêng giá trị bệnh viện đã báo cáo. Nếu có nhiều phép đo, luôn giữ từng lần. Tóm tắt xét nghiệm trong văn bản không tự trở thành chuỗi số đo.
- **Tính nhất quán** ràng buộc các liên kết cùng bệnh nhân bằng khóa ngoại. Cấm liên kết biến cố với chính nó, tạo chu trình tiền sử, ghi trùng một cặp lượt–biến cố hoặc gắn một lần đo vào hai người. Dữ liệu nguồn sai ngày vẫn được lưu ở lớp nguồn và gắn cờ, không tự đảo mốc.

## 4. Nhập liệu và lưu vết trong PostgreSQL

### 4.1. Đối soát lần nhập đầu

Nguồn đầu vào là JSON đã khử định danh của bốn đợt và kết quả [pipeline phân tích có LLM hỗ trợ](../dataset_paper/llm_supported_analysis_pipeline.md). Bảng sau là các mốc kiểm thử của bản dữ liệu tháng 11/2026. Đợt mới phải đối soát theo danh mục nguồn của chính đợt đó.

| Đơn vị đối soát | Số lượng | Cách sử dụng |
|---|---:|---|
| Tệp JSON / đối tượng trong tệp | 14.787 / 15.684 | Một tệp có thể chứa nhiều hồ sơ. Giữ tên nguồn nội bộ, vị trí từng đối tượng và dấu kiểm tra nội dung. |
| Bệnh nhân / lượt đã đối soát | 7.023 / 12.013 | Toàn bộ phạm vi có thể duyệt. |
| Lượt có nhiều nội dung JSON khác nhau | 2.840 | Cho phép so sánh bản nguồn. Khác nội dung có thể chỉ là khác thông tin hành chính. |
| Lượt từng được pipeline gắn cờ | 7.950 | Khởi tạo lý do cần xem, không giới hạn danh sách vào số này. |
| Lượt có bổ sung được chấp nhận từ LLM | 2.127 | Chỉ gắn nguồn LLM cho đúng trường được bổ sung. Tất cả vẫn chờ bác sĩ đánh giá. |
| Bệnh nhân thuộc tập nội trú chỉ số trong báo cáo | 5.299 | Mốc đối soát phân tích cũ, không dùng làm bộ lọc nhập. |

**Trình tự nhập**

1. Chạy thử đối soát trước khi ghi. Đọc danh mục tệp, checksum và `source_linkage.csv`. Kiểm tra đợt, tệp, vị trí đối tượng, mã giả danh bệnh nhân và lượt. Giữ mã có số 0 đầu dưới dạng chuỗi. Cách ly lỗi định danh hoặc checksum, báo cáo đủ số thành công, trùng, khác phiên bản và chưa ghép được.
2. Tạo hoặc tìm bản ghi theo mã ổn định trong phạm vi hệ thống nguồn. Lưu mọi lần xuất hiện, dùng chung nội dung trùng lặp khi thích hợp. Nhập lại cùng gói không sinh thêm bệnh nhân, lượt, bằng chứng hay quyết định. Bản mới khác nội dung được thêm riêng. Không suy phiên bản mới nhất từ thứ tự BN1–BN4.
3. Ghép `clean_encounters.csv.gz` của bản rule và bản có LLM theo cặp mã bệnh nhân–lượt. Kiểm tra cùng tập nguồn và phiên bản quy tắc. Dùng `llm_fields_applied`, `segments.jsonl.gz` và `evidence.jsonl.gz` để xác định nguồn từng đề xuất. Khóa đoạn bằng chứng gồm lần chạy, lượt và ID đoạn. Mã ICD trỏ về đúng khóa JSON. Nếu đoạn có nhiều bản nguồn, liên kết tất cả bản phù hợp.
4. Quy đổi `clinical_review_queue.csv` và các xung đột thành cờ có thể kiểm tra. Không tự xác nhận đề xuất máy, không ghi nhận xét bị pipeline loại như giá trị đã chấp nhận. Hồ sơ chỉ có raw vẫn mở được, có thể bổ sung thủ công. Không nhập Excel, JSON chưa khử định danh hoặc tập mẫu huấn luyện.

### 4.2. Các bảng hỗ trợ

| Phạm vi | Bảng | Trách nhiệm |
|---|---|---|
| `source` | `batches`, `files`, `source_records`, `import_issues` | Tiêu chí chọn mẫu, cửa sổ xuất, chính sách dịch ngày, checksum, vị trí đối tượng, liên kết lượt, lịch sử lỗi. Tệp gốc bất biến trong kho nội bộ. JSONB phục vụ tra cứu. |
| `extraction` | `runs`, `proposals`, `evidence`, `proposal_evidence` | Phiên bản pipeline, giá trị đề xuất, phương pháp, đoạn dẫn, vị trí trong nguồn và liên kết nhiều–nhiều. |
| `clinical` | Các bảng ở mục 3, `records`, `block_coverage` | Dữ liệu dùng chung. `records` cấp ID duy nhất cho đích được duyệt, loại bản ghi, người bệnh, phạm vi và phiên bản. Các bảng lâm sàng dùng ID này làm khóa tham chiếu. |
| `review` | `users`, `assignments`, `drafts`, `flags`, `decisions`, `decision_evidence`, `audit_events` | Tài khoản, lượt đọc, nháp cá nhân, cờ, quyết định bất biến, căn cứ và lịch sử truy cập. Quyết định hội ý tham chiếu các lần đọc trước. |

Địa chỉ một trường là `record_id + field_key`. Ví dụ, hai điểm NIHSS khác thời điểm có hai `record_id` khác nhau dù cùng khóa `total_score`. Mỗi trường trong từ điển có tên tiếng Việt, kiểu dữ liệu, đơn vị, tập giá trị, điều kiện áp dụng, nguồn, quy tắc kiểm tra và các RQ liên quan. Backend và FE dùng cùng phiên bản từ điển. JSONB chỉ dùng cho nguồn, chi tiết linh hoạt và bản chụp thay đổi. Các biến phân tích chính có cột riêng.

### 4.3. Quyết định và giá trị có hiệu lực

Mỗi lần ghi nhận giữ `record_id`, `field_key`, `assignment_id`, phiên bản nguồn và biểu mẫu, phiên bản đang sửa, thao tác, giá trị trước và sau, người duyệt, thời điểm, lý do, bằng chứng và quyết định bị thay thế nếu có. Mỗi lần hoàn tác tạo quyết định mới.

| Trạng thái | Trên màn hình có gợi ý | Trong bản xuất đã duyệt |
|---|---|---|
| Chưa duyệt hoặc đang soạn | Giá trị gợi ý có nguồn và nháp của chính người dùng | Chưa có giá trị xác nhận |
| Đã xác nhận, sửa, bổ sung hoặc chốt hội ý | Giá trị bác sĩ và đường dẫn về đề xuất ban đầu | Giá trị bác sĩ kèm nguồn và phiên bản |
| Đã duyệt vẫn chưa rõ | Chưa rõ kèm lý do | Chưa rõ. Không lấy lại gợi ý cũ để lấp chỗ trống. |
| Đang chờ đối chiếu, đọc độc lập chưa đủ, bất đồng hoặc mở lại | Trạng thái chờ và lịch sử được phép xem | Giữ dấu chờ, chưa dùng làm giá trị đã xác nhận |

Bản nháp tự lưu theo người dùng trên máy chủ. Khi rời màn hình phải báo nếu còn thay đổi chưa lưu. Backend kiểm tra phiên bản khi ghi, lưu quyết định, cập nhật giá trị có hiệu lực và cờ liên quan trong cùng một giao dịch. Gửi lại cùng yêu cầu không tạo lần duyệt thứ hai. Nếu phiên bản đã thay đổi, trả xung đột, giữ nháp và cho so sánh trước khi nộp lại. Hai lượt đọc độc lập lưu riêng đến khi đủ điều kiện chốt.

### 4.4. Giao tiếp giữa giao diện và backend

Các đường dẫn dưới đây dùng tiền tố `/api/v1`. Máy chủ lấy danh tính từ phiên đăng nhập và xác định chế độ đọc từ phân công. Không cho trình duyệt tự bật quyền xem đề xuất hoặc tự chọn người ký quyết định.

| Thao tác | API | Hành vi bắt buộc |
|---|---|---|
| Xem danh sách | `GET /worklist` | Phân trang, lọc, sắp xếp và đếm theo bệnh nhân hoặc lượt ở máy chủ. Chế độ độc lập trả danh sách trung tính. |
| Nhận việc | `POST /assignments` | Giữ một người phụ trách cho cùng phạm vi duyệt có gợi ý. Mỗi lần đọc độc lập có mã phân công riêng. |
| Mở hồ sơ | `GET /assignments/{id}/chart` | Trả dòng thời gian, nhóm trường, phiên bản và trạng thái được phép xem. Tải nội dung chi tiết theo lượt được chọn. |
| Xem nguồn | `GET /assignments/{id}/sources/{source_record_id}` | Chỉ trả đối tượng JSON đúng phạm vi. Truy cập bằng mã nội bộ, không nhận đường dẫn tệp từ trình duyệt. |
| Bổ sung | `POST /patients`, `POST /assignments/{id}/records` | Kiểm tra trùng, loại bản ghi, quan hệ bệnh nhân, nguồn và độ chính xác thời gian. Tách thao tác tạo khỏi sửa trường đang có. |
| Lưu nháp và nộp | `PUT /assignments/{id}/draft`, `POST /assignments/{id}/decisions` | Nháp riêng cho từng bác sĩ. Mỗi quyết định chỉ rõ trường, phiên bản đã đọc, hành động, giá trị, căn cứ và lý do khi cần. |
| Xem lịch sử, hội ý | `GET /assignments/{id}/history`, `POST /assignments/{id}/submit` | Kiểm tra trường còn chờ, đóng lần đọc, đối chiếu các lần đã nộp và tạo phân công hội ý nếu cần. Người hội ý dùng cùng biểu mẫu quyết định. |

Mọi yêu cầu tạo hoặc nộp có khóa chống ghi lặp. Lệnh sửa gửi phiên bản đã đọc qua `If-Match`. Nếu phiên bản cũ, trả `412` và cho tải lại phần được phép xem. Trả `409` cho xung đột nhận việc hoặc nghi trùng, `422` kèm tên trường cho giá trị không hợp lệ. Chỉ báo “Đã lưu” sau phản hồi thành công. Khi đổi lượt, không hiển thị kết quả của yêu cầu trước nếu về muộn.

## 5. Vận hành và đầu ra

- **Web chỉ phục vụ bác sĩ.** Mỗi người có tài khoản riêng. Tạo tài khoản, nhập theo đợt, cấu hình đợt đọc độc lập, sao lưu và xuất dữ liệu qua lệnh quản trị nội bộ có kiểm soát. Không cần màn hình quản lý vai trò. Người hội ý là bác sĩ được giao một hồ sơ cụ thể.
- **Truy cập.** Danh sách toàn bộ chỉ hiện phạm vi nghiên cứu được cấp. Backend kiểm tra quyền theo hồ sơ và lượt đọc ở mọi đường truy cập, kể cả JSON, lịch sử và bằng chứng. Người đọc độc lập không thể mở cùng hồ sơ qua chế độ có gợi ý trong đợt đánh giá. Tài khoản web không có quyền sửa nguồn hoặc tải toàn bộ kho dữ liệu.
- **Bảo vệ dữ liệu.** Triển khai trong môi trường nội bộ có xác thực, kết nối mã hóa, phiên hết hạn và sao lưu có thử khôi phục. Tách bảng ánh xạ HIS khỏi ứng dụng, không đưa mã định danh trực tiếp vào ghi chú. Rà soát định danh sót trong văn bản. Nếu phát hiện, khóa hiển thị bản có vấn đề và xử lý ở nguồn. Nhật ký truy cập chỉ giữ mã nội bộ, tác nhân, thao tác và thời điểm, không ghi nội dung bệnh án.
- **Xuất dữ liệu nghiên cứu.** Tạo bản chụp bất biến gồm bảng lâm sàng theo đúng đơn vị quan sát, bảng liên kết, phạm vi theo dõi và trạng thái từng trường. Giữ cả bản ghi thiếu hoặc chưa duyệt để tính mẫu số. Tách giá trị nguồn, gợi ý máy và kết luận bác sĩ. Mặc định loại văn bản tự do, JSON gốc, mã HIS và danh tính người duyệt. Ghi phiên bản nguồn, từ điển, mốc chốt, số lượng và checksum trong danh mục xuất.
- **Tái sử dụng về sau.** Nhóm phân tích chọn đợt chỉ số, tiêu chí so sánh và biến dẫn xuất từ bản chụp. Nếu nghiên cứu dự đoán, chỉ dùng thông tin có bằng chứng đã sẵn sàng tại mốc dự đoán theo đề cương. Kiểm chứng hồi cứu không làm một trường trở thành thông tin đã biết trong quá khứ.

## 6. Tiêu chí nghiệm thu v1

| Tình huống kiểm thử | Kết quả cần đạt |
|---|---|
| Nhập lại toàn bộ gói hiện tại hai lần | Khớp các mốc mục 4.1. Không phát sinh bản trùng, không mất quyết định cũ. |
| Một tệp chứa nhiều người, một lượt xuất hiện nhiều bản | Bác sĩ chỉ thấy đúng đối tượng thuộc lượt được phép xem. So sánh được từng phiên bản và truy ngược đúng nguồn. |
| Ca không có cảnh báo và ca có nhiều cờ | Cả hai đều tìm được. Bộ lọc, cờ, lý do và số đếm dẫn đến đúng trường, không đếm lặp. |
| Tuổi xung đột, bác sĩ tra HIS và sửa | Lưu tuổi tại đúng lượt cùng nguồn và lý do. Các bản JSON và giá trị máy giữ nguyên. |
| Hai lần đo NIHSS, một lần chưa rõ mốc | Sửa mốc của một lần không đổi lần còn lại. Không tự gán điểm thiếu mốc thành điểm vào viện. |
| Chỉ có kế hoạch IVT, chưa biết đã dùng hay chưa | Giữ kế hoạch và tình trạng thực hiện chưa rõ. Không tự điền giờ dùng thuốc. |
| Thêm biến cố cũ chỉ biết năm, liên kết nhiều lượt cùng đợt | Dòng thời gian đúng độ chính xác, không tạo lượt giả hay tăng số biến cố khi chỉ thêm liên kết. |
| Chuyển viện, chưa có kết quả sau chuyển | Không tự suy ra sống còn hoặc không tái phát. Có thể bổ sung thông tin theo dõi sau đó. |
| Nguồn mới sau duyệt, hai người cùng sửa hoặc mạng gửi lặp | Mở lại đúng trường thay đổi, giữ lịch sử và bản nháp, không ghi đè hoặc nhân đôi quyết định. |
| Hai bác sĩ đọc độc lập và bất đồng | Dữ liệu trả về không lộ gợi ý hay kết luận của nhau. Chỉ chốt sau khi người thứ ba xử lý. |
| Đổi lượt trong lúc tải hoặc thử truy cập nguồn ngoài phân công | Giao diện không ghép bằng chứng của lượt cũ vào lượt mới. Máy chủ từ chối truy cập ngoài phạm vi ngay cả khi biết mã bản ghi. |
| Chốt bản xuất rồi sửa hồ sơ | Bản cũ tái lập được. Bản mới phản ánh thay đổi và trạng thái xác minh, không chứa nhãn thử nghiệm. |

Trước khi mở cho toàn nhóm, thử với bác sĩ trên hồ sơ có đủ các tình huống trên. Ghi nhận lỗi tìm bằng chứng, sửa nhầm lượt, mất nháp và hiểu nhầm trạng thái. Dùng phản hồi để điều chỉnh giao diện. Phạm vi rà soát vẫn là toàn bộ dữ liệu.

**Tài liệu định hướng** — GS. David Sibbritt, *Research Questions from the Bach Mai Stroke Clinic Dataset*, tháng 12/2026. [Bản PDF trong workspace](../dataset_paper/Bach%20Mai%20Stroke%20Clinic%20Dataset%20-%20Research%20Questions.pdf).
