# MELI Stroke inference và giao diện tích hợp

Module này chạy checkpoint HACED-Rank MIMIC-IV stroke v2.1, trả dự đoán cho 7, 30, 90, 180 và 365 ngày. Mỗi assessment còn có ba phương pháp đối chiếu từ `src/risk_calculators`, xu hướng lab theo visit, thống kê phạm vi dữ liệu, và giải thích dựa trên thử loại bỏ đầu vào. Assessment và job được lưu trong PostgreSQL; file upload không được giữ trên ổ đĩa sau khi parse. Checkpoint nhị phân vẫn được mount read-only theo path cấu hình.

## Chạy bằng Docker Compose

Từ thư mục gốc repo:

```bash
docker compose -f stroke_inference/compose.yaml up --build -d
docker compose -f stroke_inference/compose.yaml ps
curl http://localhost:8000/health/ready
```

Mở **`http://localhost:8000/`** để dùng giao diện. Trang cũng có tại `http://localhost:8000/MELIStroke.html`; các endpoint API vẫn ở `http://localhost:8000/v1/...` và Swagger tại `http://localhost:8000/docs`. Không cần chạy thêm web server cho HTML.

Compose chạy PostgreSQL, API, worker xử lý upload/giải thích và Nginx phục vụ giao diện. Nginx chuyển tiếp `/v1`, `/health` và tài liệu API đến FastAPI trong mạng Docker; FE gọi API cùng origin nên không cần cấu hình CORS khi triển khai theo cách này. Dữ liệu PostgreSQL nằm trong named volume `stroke_postgres_data`, được giữ lại khi `docker compose down`. Lần build đầu cần mạng để tải Clinical-Longformer; checkpoint HACED được mount từ `results/sequence_stroke_v2_1_haced_rank/exp21_haced_rank_no_historical/models` trên máy host.

Mặc định cổng web chỉ bind vào `127.0.0.1:8000`. Khi cần hệ thống khác truy cập qua mạng, cấu hình `HACED_BIND_HOST=0.0.0.0` và `HACED_PORT` theo môi trường, rồi trỏ menu của hệ thống đó đến URL trang. Các link sang sản phẩm MELI khác trong mock HTML vẫn là link tương đối; cần thay bằng URL thật khi kết nối điều hướng liên sản phẩm. FE được build từ `stroke_inference/ui` trong Docker; nếu sửa `stroke_main.html`, `stroke_integration.js` hoặc `stroke_integration.css`, chạy lại `docker compose -f stroke_inference/compose.yaml up --build -d stroke-web` để cập nhật. File `MELIStroke.html` cũng có thể tạo lại để bàn giao riêng bằng `python3 stroke_inference/ui/build_html.py`.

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

API trả `job_id`; gọi `GET /v1/jobs/{job_id}` đến khi `status=completed`, rồi mở `assessment_ids[]` bằng API lấy assessment. JSON có thể chứa một object, mảng object hoặc `{ "records": [...] }`; JSONL cũng được hỗ trợ. CSV/XLSX dùng **một hàng cho một visit**, gộp các hàng theo `(patient_id,index_time)`. Các ô `diagnoses_icd`, `labs`, `clinical_context`, `omr`, `medications`, `notes` nhận JSON. Các cột bắt buộc: `patient_id,index_time,admit_time,discharge_time,age,sex`. Xem `GET /v1/schema` để biết toàn bộ cột. Lỗi parse/validation trả 422; file quá lớn hoặc quá nhiều assessment trả 413.

### Bộ file mock để thử import và giao diện

Ba file [`mock_8_visits.json`](examples/mock_8_visits.json), [`mock_8_visits.csv`](examples/mock_8_visits.csv) và [`mock_8_visits.xlsx`](examples/mock_8_visits.xlsx) chứa **cùng một bệnh nhân giả lập** với 8 visit, mỗi visit có đủ 15 lab của model, ICD, ba loại note, thời gian note, thuốc, OMR, ngữ cảnh và các trường lâm sàng cho ba thang điểm đối chiếu. `index_time` là `2180-12-01T09:00:00`, sau visit cuối. CSV/XLSX có 8 hàng dữ liệu, một hàng cho mỗi visit; các ô danh sách/object dùng JSON. Khoảng tham chiếu và dữ liệu lâm sàng trong bộ này chỉ để thử giao diện, không phải ngưỡng áp dụng cho người bệnh thực.

Trong giao diện `MELIStroke.html`, chọn một trong ba file ở mục **Hoặc tải file dữ liệu**, rồi bấm **Phân tích file**. Hoặc thử API trực tiếp:

```bash
curl -sS -F file=@stroke_inference/examples/mock_8_visits.csv \
  http://localhost:8000/v1/assessments/file
```

Thay `.csv` bằng `.xlsx` hoặc `.json` để thử hai định dạng còn lại. API trả một `job_id`; xem `GET /v1/jobs/{job_id}` để lấy `result_json.assessment_ids[0]`, rồi xem `GET /v1/assessments/{assessment_id}`. Nếu cần tạo lại cả ba file từ cùng nguồn, chạy `python stroke_inference/examples/generate_mock_8_visits.py` trong môi trường đã cài `openpyxl`.

Yêu cầu giải thích cho một assessment đã có:

```bash
curl -sS -X POST http://localhost:8000/v1/assessments/ASSESSMENT_ID/explanation
```

Theo dõi `job_id` qua `GET /v1/jobs/{job_id}` và lấy kết quả cuối qua `GET /v1/assessments/{assessment_id}`. Giải thích trả chênh lệch xác suất ở cả năm horizon khi bỏ nhóm ICD, lab, note, nhân khẩu học, thời gian và một số visit. Token note là điểm attention để tham khảo; không phải mức ảnh hưởng nhân quả. Worker lưu kết quả vào PostgreSQL nên có thể mở lại.

Hai endpoint cũ `POST /v1/predict` và `POST /v1/predict/file` vẫn dùng được và giờ cũng lưu assessment; response cũ được giữ để tương thích. Khi tích hợp FE mới, dùng `/v1/assessments` để có đầy đủ insight và ID lưu trữ.

## Cấu trúc đầu vào và ý nghĩa các kết quả

`patient_id` là mã bên hệ thống gọi; `index_time` là thời điểm bắt đầu năm horizon. `input_visits[]` chứa các visit kết thúc **trước** thời điểm đó. Visit có thời gian nhập/ra viện, `demographics`, `diagnoses_icd`, `labs`, `notes` và tùy chọn `clinical_context` cho các thang điểm. Mã ICD dùng dạng `10:I10` hoặc `9:4019`; lab name dùng đúng danh sách `/v1/schema`. Model hiện chỉ dùng ICD, lab, demographics, khoảng cách giữa các visit và note `discharge`/`radiology`; `clinical_context`, OMR, thuốc và khoảng tham chiếu chỉ phục vụ phương pháp đối chiếu, trend hoặc bối cảnh dữ liệu. Model dùng tối đa 50 visit gần nhất; API nhận tối đa 500 visit.

Mỗi `prediction.horizons[]` có `label`, `horizon_days`, `end_time`, `probability` trong `[0,1]` và `predicted` theo ngưỡng kỹ thuật. Đây là xác suất trong khoảng từ `index_time` đến cuối horizon tương ứng; không phải xác suất độc lập của từng đoạn. API không sửa các xác suất để ép tăng đơn điệu. Với checkpoint hiện tại, `index_time` dùng để kiểm tra lịch sử và tính các mốc horizon; đặc trưng khoảng cách từ visit cuối đến `index_time` **không** đi trực tiếp vào model.

Ba `comparators[]` có đơn vị khác nhau:

- `framingham_10y`: xác suất đột quỵ 10 năm nếu thỏa quần thể của công thức.
- `cha2ds2_vasc`: điểm cho nhóm rung nhĩ, không phải xác suất trong các horizon HACED.
- `brain_care_proxy`: điểm chuẩn hóa từ thành phần có quan sát, không phải Brain Care Score đầy đủ hay xác suất đột quỵ.

Mỗi kết quả có `status`, `missing_fields` và `assumptions`; giao diện hiển thị các giới hạn này. Dữ liệu không có mã ICD chưa chứng minh bệnh vắng mặt; nên nhập `clinical_context` với trạng thái có/không/chưa rõ khi đã xác minh.

`trends[]` dùng đúng các lab đầu vào theo visit, giữ riêng chuỗi khác đơn vị. Khoảng tham chiếu lấy theo thứ tự: khoảng nằm trong lab của request → catalog `lab_reference_ranges` trong PostgreSQL theo tên/đơn vị/tuổi/giới → `null` nếu không có. Dataset v2.1 giữ median lab theo visit nhưng không giữ khoảng tham chiếu từ bản MIMIC gốc, nên không có ngưỡng mặc định nào được suy đoán từ thống kê chuẩn hóa của model. Khi cần vùng tham chiếu cho dữ liệu thực, nạp nguồn của phòng xét nghiệm vào bảng này hoặc truyền `reference_low`, `reference_high`, `reference_source` trong lab. Body mẫu dùng khoảng tham chiếu **minh họa** từ phiếu ví dụ, không dùng làm mặc định lâm sàng.

## Cấu hình

Đổi checkpoint cùng kiến trúc mà không sửa code:

```bash
HACED_MODEL_DIR=/absolute/path/to/checkpoints \
HACED_CHECKPOINT_FILE=new_best.pth \
docker compose -f stroke_inference/compose.yaml up --build -d
```

Nếu model mới đổi kiến trúc, vocab, lab stats hoặc tokenizer thì phải đồng bộ assets/config tương ứng và rebuild image; loader kiểm tra trọng số đầy đủ. Các biến khác: `HACED_BIND_HOST`, `HACED_PORT`, `HACED_DEVICE`, `HACED_THRESHOLD`, `HACED_CORS_ORIGINS`, `HACED_MAX_UPLOAD_BYTES`, `HACED_MAX_BATCH_SIZE`, `STROKE_DB_USER`, `STROKE_DB_PASSWORD`, `STROKE_DB_NAME`. Hãy đổi mật khẩu DB khi deploy. API và PostgreSQL chỉ ở mạng Compose; Nginx là dịch vụ duy nhất publish cổng ra host.

API chưa có xác thực người dùng; phần đăng nhập trong mock MELI chỉ là giao diện. Khi nối dữ liệu bệnh nhân thật, đặt cổng web sau cơ chế xác thực/phân quyền của MELI. Chỉ cần `HACED_CORS_ORIGINS` nếu một FE ở origin khác gọi API trực tiếp. Checkpoint này được huấn luyện từ MIMIC-IV; cần đánh giá lại hiệu năng, hiệu chuẩn xác suất và ngưỡng trên quần thể triển khai trước khi dùng cho quyết định lâm sàng.

## Kiểm tra

```bash
python3 -m compileall -q stroke_inference
docker compose -f stroke_inference/compose.yaml config --quiet
```

Các test API, import file và insight nằm trong `stroke_inference/tests`. Trong môi trường đã cài `requirements.txt` và pytest, chạy `python -m pytest -q stroke_inference/tests`. Để kiểm tra đầy đủ với checkpoint, chạy API Docker, gửi body mẫu và xác nhận `GET /v1/assessments/{id}` trả cùng kết quả đã lưu.
