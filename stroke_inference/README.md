# MELI Stroke inference và giao diện tích hợp

Module này chạy **HACED–PhoBERT scratch, internal admission v3, checkpoint best fold 1**. API chỉ xuất các horizon 7, 30, 90 ngày có nhãn quan sát trong cohort; 180/365 ngày không được đưa ra vì không có nhãn để đánh giá. Input của model là các encounter **đã ra viện trước lúc nhập viện cần dự đoán**, gồm ICD, 15 lab chuẩn hóa theo *train partition của fold 1*, nhân khẩu học, thời gian giữa các encounter và note tiếng Việt gốc `notes_vi` (PhoBERT-v2 + underthesea). Không dịch note sang tiếng Anh. `probability` là tên trường API giữ tương thích nhưng **điểm thô chưa hiệu chuẩn thành xác suất cá nhân**; `predicted` dùng ngưỡng kỹ thuật 0,5, chưa tuning. Đây chỉ là bản chạy thử, không dùng để ra quyết định lâm sàng.

Mỗi assessment còn có ba phương pháp đối chiếu từ `src/risk_calculators`, xu hướng lab theo visit, thống kê phạm vi dữ liệu và giải thích dựa trên thử loại bỏ đầu vào. Assessment và job được lưu trong PostgreSQL; file upload không được giữ trên ổ đĩa sau khi parse. Checkpoint được mount read-only.

## Chạy bằng Docker Compose

Từ thư mục gốc repo:

```bash
docker compose -f stroke_inference/compose.yaml up --build -d
docker compose -f stroke_inference/compose.yaml ps
curl http://localhost:8000/health/ready
```

Mở **`http://localhost:8000/`** để dùng giao diện. Trang cũng có tại `http://localhost:8000/MELIStroke.html`; các endpoint API vẫn ở `http://localhost:8000/v1/...` và Swagger tại `http://localhost:8000/docs`. Không cần chạy thêm web server cho HTML.

Compose chạy PostgreSQL, API, worker xử lý upload/giải thích và Nginx phục vụ giao diện. Nginx chuyển tiếp `/v1`, `/health` và tài liệu API đến FastAPI trong mạng Docker. Dữ liệu PostgreSQL nằm trong named volume `stroke_postgres_data`, được giữ lại khi cập nhật container. Lần build đầu cần mạng để tải PhoBERT-v2; checkpoint được mount từ `results/haced/stroke_internal_admission_v3/HACED_Internal_Admission_PhoBERT_Scratch_5Fold/models` trên host. Nếu Compose cũ đang chạy, `up --build -d` sẽ thay API/web/worker nhưng **không xóa** cơ sở dữ liệu.

Mặc định cổng web chỉ bind vào `127.0.0.1:8000`. Khi cần hệ thống khác truy cập qua mạng, cấu hình `HACED_BIND_HOST=0.0.0.0` và `HACED_PORT` theo môi trường, rồi trỏ menu của hệ thống đó đến URL trang. Các link sang sản phẩm MELI khác trong template vẫn là link tương đối; cần thay bằng URL thật khi kết nối điều hướng liên sản phẩm.

UI dùng thiết kế [`assets/MELIStroke_Standalone.html`](assets/MELIStroke_Standalone.html) làm nguồn cho header, navigation, màu và font nhúng (Nunito Sans, Plus Jakarta Sans, Poppins). Builder ghép `ui/stroke_main.html`, `ui/stroke_integration.css`, `ui/stroke_integration.js` vào template và loại logic risk/chart giả lập. Form và kết quả sử dụng API thật; các script menu, tài khoản và kéo thả file của thiết kế được giữ lại. Font được nhúng nên không cần Google Fonts. Không sửa tay `ui/MELIStroke.html`, vì đây là file sinh tự động. Khi chuyển code sang server khác cần mang theo cả template trong `assets/`.

Để cập nhật riêng giao diện trên hệ thống đang chạy:

```bash
docker compose -f stroke_inference/compose.yaml up --build -d --no-deps stroke-web
```

Lệnh này chỉ rebuild/recreate web, API và checkpoint đang phục vụ được giữ nguyên. File HTML đơn để bàn giao được tạo bằng `python3 stroke_inference/ui/build_html.py`; Docker cũng tự chạy builder này khi build web.

## Thử API

Body mẫu có hai visit, lab thực theo visit và thông tin bổ sung cho các thang điểm: [`examples/assessment_multivisit.json`](examples/assessment_multivisit.json).

```bash
curl -sS -X POST http://localhost:8000/v1/assessments \
  -H 'Content-Type: application/json' \
  --data-binary @stroke_inference/examples/assessment_multivisit.json
```

Response có `assessment_id`, `prediction.horizons[]`, `comparators[]`, `trends[]`, `data_summary` và `explanation.status`. Lấy lại kết quả qua `GET /v1/assessments/{assessment_id}`. `GET /v1/schema` cung cấp lab/horizon, nhãn tiếng Việt, trường form, cột CSV/XLSX và các khoảng tham chiếu trong catalog PostgreSQL. Tài liệu tương tác: `http://localhost:8000/docs`.

Gửi file JSON/CSV/XLSX:

```bash
curl -sS -F file=@stroke_inference/examples/assessment_multivisit.json \
  http://localhost:8000/v1/assessments/file
```

API trả `job_id`; gọi `GET /v1/jobs/{job_id}` đến khi `status=completed`, rồi mở `assessment_ids[]` bằng API lấy assessment. JSON có thể chứa một object, mảng object hoặc `{ "records": [...] }`; JSONL cũng được hỗ trợ. CSV/XLSX dùng **một hàng cho một visit**, gộp các hàng theo `(patient_id,index_time)`. Các ô `diagnoses_icd`, `labs`, `clinical_context`, `omr`, `medications`, `notes_vi` nhận JSON. Có thể dùng `notes_vi_discharge` và `notes_vi_radiology` làm cột riêng. Các cột bắt buộc: `patient_id,index_time,admit_time,discharge_time,age,sex`. Các cột `notes` tiếng Anh cũ bị từ chối rõ ràng. Xem `GET /v1/schema` để biết toàn bộ cột. Lỗi parse/validation trả 422; file quá lớn hoặc quá nhiều assessment trả 413.

### Bộ file mock để thử import và giao diện

Ba file [`mock_8_visits.json`](examples/mock_8_visits.json), [`mock_8_visits.csv`](examples/mock_8_visits.csv) và [`mock_8_visits.xlsx`](examples/mock_8_visits.xlsx) chứa **cùng một bệnh nhân giả lập** với 8 visit, mỗi visit có đủ 15 lab theo đơn vị chuẩn của model, ICD, hai kênh note tiếng Việt gốc, thời gian note, thuốc, OMR, ngữ cảnh và các trường lâm sàng cho ba thang điểm đối chiếu. `index_time` là `2180-12-01T09:00:00`, sau visit cuối. CSV/XLSX có 8 hàng dữ liệu, một hàng cho mỗi visit; các ô danh sách/object dùng JSON. Khoảng tham chiếu và dữ liệu lâm sàng trong bộ này chỉ để thử giao diện, không phải ngưỡng áp dụng cho người bệnh thực.

Trong giao diện `MELIStroke.html`, chọn một trong ba file ở mục **Tải dữ liệu lên**, rồi bấm **Phân tích file**. Hoặc thử API trực tiếp:

```bash
curl -sS -F file=@stroke_inference/examples/mock_8_visits.csv \
  http://localhost:8000/v1/assessments/file
```

Thay `.csv` bằng `.xlsx` hoặc `.json` để thử hai định dạng còn lại. API trả một `job_id`; xem `GET /v1/jobs/{job_id}` để lấy `result_json.assessment_ids[0]`, rồi xem `GET /v1/assessments/{assessment_id}`. Nếu cần tạo lại cả ba file từ cùng nguồn, chạy `python stroke_inference/examples/generate_mock_8_visits.py` trong môi trường đã cài `openpyxl`.

Yêu cầu giải thích cho một assessment đã có:

```bash
curl -sS -X POST http://localhost:8000/v1/assessments/ASSESSMENT_ID/explanation
```

Theo dõi `job_id` qua `GET /v1/jobs/{job_id}` và lấy kết quả cuối qua `GET /v1/assessments/{assessment_id}`. Giải thích trả chênh lệch điểm ở ba horizon khi bỏ nhóm ICD, lab, note, nhân khẩu học, thời gian và một số visit. PhoBERT dùng nhiều chunk mỗi visit; giao diện chỉ cho biết chunk nào được chú ý, **không** suy diễn mức đóng góp của token hoặc tác động nhân quả. Worker lưu kết quả vào PostgreSQL nên có thể mở lại.

Hai endpoint cũ `POST /v1/predict` và `POST /v1/predict/file` vẫn dùng được và giờ cũng lưu assessment; response cũ được giữ để tương thích. Khi tích hợp FE mới, dùng `/v1/assessments` để có đầy đủ insight và ID lưu trữ.

## Cấu trúc đầu vào và ý nghĩa các kết quả

`patient_id` là mã bên hệ thống gọi; `index_time` phải là **thời điểm nhập viện của encounter cần dự đoán**, không phải ngày ra viện. `input_visits[]` chỉ chứa các encounter kết thúc **trước** thời điểm đó; tuyệt đối không đưa dữ liệu của encounter index vào input. Visit có thời gian nhập/ra viện, `demographics`, `diagnoses_icd`, `labs`, `notes_vi` và tùy chọn `clinical_context` cho các thang điểm. Mã ICD dùng dạng `10:I10` hoặc `9:4019`; lab name và đơn vị chuẩn phải đúng `/v1/schema`. Không tự động đổi đơn vị lab. Model dùng ICD, lab, demographics, khoảng cách giữa các visit và `notes_vi.discharge`/`notes_vi.radiology`; `clinical_context`, OMR, thuốc và khoảng tham chiếu chỉ phục vụ phương pháp đối chiếu, trend hoặc bối cảnh dữ liệu. Model dùng tối đa 50 visit gần nhất; API nhận tối đa 500 visit.

Trường `demographics.race` của toàn bộ cohort huấn luyện là `OTHER`; API từ chối mã khác để tránh đầu vào ngoài phân bố huấn luyện. Đây là **mã hóa kỹ thuật**, không phải kết luận về chủng tộc của người bệnh.

Mỗi `prediction.horizons[]` có `label`, `horizon_days`, `end_time`, `probability` trong `[0,1]` và `predicted` theo ngưỡng kỹ thuật. Tên trường `probability` được giữ cho client cũ, nhưng giá trị **chưa hiệu chuẩn** và không nên hiển thị như nguy cơ phần trăm đáng tin cậy. API không ép các điểm tăng đơn điệu. `index_time` dùng để kiểm tra lịch sử và tính mốc horizon; khoảng cách từ visit cuối đến `index_time` **không** đi trực tiếp vào model, giống đường huấn luyện.

Ba `comparators[]` có đơn vị khác nhau:

- `framingham_10y`: xác suất đột quỵ 10 năm nếu thỏa quần thể của công thức.
- `cha2ds2_vasc`: điểm cho nhóm rung nhĩ, không phải xác suất trong các horizon HACED.
- `brain_care_proxy`: điểm chuẩn hóa từ thành phần có quan sát, không phải Brain Care Score đầy đủ hay xác suất đột quỵ.

Mỗi kết quả có `status`, `missing_fields` và `assumptions`; giao diện hiển thị các giới hạn này. Dữ liệu không có mã ICD chưa chứng minh bệnh vắng mặt; nên nhập `clinical_context` với trạng thái có/không/chưa rõ khi đã xác minh.

`trends[]` dùng đúng các lab đầu vào theo visit. Khoảng tham chiếu lấy theo thứ tự: khoảng nằm trong lab của request → catalog `lab_reference_ranges` trong PostgreSQL theo tên/đơn vị/tuổi/giới → `null` nếu không có. Cohort v3 không cung cấp khoảng tham chiếu mặc định; không suy đoán ngưỡng lâm sàng từ thống kê chuẩn hóa của model. Khi cần vùng tham chiếu cho dữ liệu thực, nạp nguồn của phòng xét nghiệm vào bảng này hoặc truyền `reference_low`, `reference_high`, `reference_source` trong lab. Body mẫu dùng khoảng tham chiếu **minh họa**, không dùng làm mặc định lâm sàng.

## Cấu hình

Checkpoint mặc định là `haced_fold_1_best.pth` của experiment `scratch_phobert`. Năm fold là năm mô hình khác nhau; lab stats đi kèm hiện chỉ đúng với **fold 1**. Không thay riêng `HACED_CHECKPOINT_FILE` sang fold khác mà giữ `lab_stats_phobert_fold_1.json`. Để tái tạo artifact chuẩn hóa fold 1 từ cohort (không train lại):

```bash
python -m stroke_inference.build_artifacts
```

Nếu di chuyển thư mục checkpoint fold 1, chỉnh path mount:

```bash
HACED_MODEL_DIR=/absolute/path/to/checkpoints \
docker compose -f stroke_inference/compose.yaml up --build -d
```

Nếu đổi model/fold, phải tái tạo lab stats train-fold, đồng bộ vocab, tokenizer và config trước khi khởi động; loader kiểm tra trọng số đầy đủ. Các biến khác: `HACED_BIND_HOST`, `HACED_PORT`, `HACED_DEVICE`, `HACED_THRESHOLD`, `HACED_CORS_ORIGINS`, `HACED_MAX_UPLOAD_BYTES`, `HACED_MAX_BATCH_SIZE`, `STROKE_DB_USER`, `STROKE_DB_PASSWORD`, `STROKE_DB_NAME`. Hãy đổi mật khẩu DB khi deploy. API và PostgreSQL chỉ ở mạng Compose; Nginx là dịch vụ duy nhất publish cổng ra host.

API chưa có xác thực người dùng. Nút tài khoản và các link liên sản phẩm được giữ từ template MELICARE; trang đăng nhập/dashboard thuộc hệ thống MELICARE và không nằm trong web image này. Các control đó không tự bổ sung xác thực cho API inference. Khi nối dữ liệu bệnh nhân thật, đặt cổng web sau cơ chế xác thực/phân quyền của MELI. Chỉ cần `HACED_CORS_ORIGINS` nếu một FE ở origin khác gọi API trực tiếp. Bản này chỉ dành cho thử nghiệm/shadow mode; chưa xác nhận hiệu chuẩn xác suất hay ngưỡng để tác động quyết định lâm sàng.

## Kiểm tra

```bash
python3 -m compileall -q stroke_inference
docker compose -f stroke_inference/compose.yaml config --quiet
```

Các test API, import file và insight nằm trong `stroke_inference/tests`. Trong môi trường đã cài `requirements.txt` và pytest, chạy `python -m pytest -q stroke_inference/tests`. Để kiểm tra đầy đủ với checkpoint, chạy API Docker, gửi body mẫu và xác nhận `GET /v1/assessments/{id}` trả cùng kết quả đã lưu.
