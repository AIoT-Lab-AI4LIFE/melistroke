# MELI Stroke inference và giao diện tích hợp

Module này chạy **HACED–PhoBERT scratch, internal admission v3, checkpoint best fold 1**. API chỉ xuất các horizon 7, 30, 90 ngày có nhãn quan sát trong cohort; 180/365 ngày không được đưa ra vì không có nhãn để đánh giá. Input của model là các encounter **đã ra viện trước lúc nhập viện cần dự đoán**, gồm ICD, 15 lab chuẩn hóa theo *train partition của fold 1*, nhân khẩu học, thời gian giữa các encounter và note tiếng Việt gốc `notes_vi` (PhoBERT-v2 + underthesea). Không dịch note sang tiếng Anh. `probability` là tên trường API giữ tương thích nhưng **điểm thô chưa hiệu chuẩn thành xác suất cá nhân**; `predicted` dùng ngưỡng kỹ thuật 0,5, chưa tuning. Đây chỉ là bản chạy thử, không dùng để ra quyết định lâm sàng.

Mỗi assessment còn có ba phương pháp đối chiếu từ `src/risk_calculators`, xu hướng lab theo visit, thống kê phạm vi dữ liệu và giải thích dựa trên thử loại bỏ đầu vào. Assessment và job được lưu trong PostgreSQL; file upload không được giữ trên ổ đĩa sau khi parse. Checkpoint được mount read-only.

## Liên thông Melidata: hồ sơ → dự đoán → bấm lưu

Luồng mới dùng Melidata làm kho hồ sơ chung qua HTTP. Stroke giữ database nghiệp vụ cho input snapshot, model/assessment/job và publication intent; không truy cập thẳng DB Melidata. Bản kỹ thuật được lưu khi infer, kết quả dùng chung chỉ được công bố khi người dùng bấm **Lưu kết quả AI vào hồ sơ**.

### Chạy cả hệ thống bằng Docker

Từ repo root:

```bash
docker compose -f stroke_inference/compose.yaml -f stroke_inference/compose.shared.yaml up --build -d
docker compose -f stroke_inference/compose.yaml -f stroke_inference/compose.shared.yaml --profile demo run --rm melidata-demo
```

Mở **http://localhost:8888**. Tìm mã `MELI-DEMO-008`, chọn bệnh nhân, nhập thời điểm `2024-01-15 09:00` nếu browser dùng giờ Việt Nam, để chế độ **Đã có tại nguồn**, bấm **Xem dữ liệu hồ sơ** rồi **Dự đoán từ hồ sơ**. Seed có 8 visit, đủ 15 lab/visit, note Việt, ICD, thuốc và clinical context, chỉ dùng dữ liệu giả lập. Lệnh seed có thể chạy lại không tạo trùng. Melidata/Swagger ở `http://localhost:3200/docs`.

Mốc trên tương đương `2024-01-15T02:00:00Z`; datetime-local trên form dùng timezone của browser. `system_as_of` ở mốc lịch sử này sẽ không có dữ liệu vừa import hôm nay. Header/navigation/font chung của MELI được giữ trong template.

### Dùng Melidata trên domain riêng

```bash
cp stroke_inference/.env.example stroke_inference/.env
# Sửa MELIDATA_BASE_URL, MELIDATA_TENANT_ID và các biến deploy trong file .env.
docker compose --env-file stroke_inference/.env -f stroke_inference/compose.yaml up --build -d
```

`MELIDATA_BASE_URL=https://melidata.example.com` là origin service, không kèm `/fhir/r4`. **Không ghép compose.shared.yaml** khi dùng domain riêng. FE tiếp tục gọi stroke cùng origin; chỉ backend cần URL Melidata. `STROKE_PUBLIC_BASE_URL` dùng cho reference tới snapshot lớn; `STROKE_INPUT_TIMEZONE` chỉ diễn giải thời gian thiếu timezone của assessment legacy khi công bố, không thay preprocessing/checkpoint.

Cấu hình tối thiểu khi đổi môi trường:

| Biến `.env` | Khi cần sửa |
|---|---|
| `MELIDATA_BASE_URL` | Đổi địa chỉ Melidata. Đây là biến duy nhất cần đổi nếu tenant và địa chỉ Stroke vẫn giữ nguyên. |
| `STROKE_PUBLIC_BASE_URL` | Khi địa chỉ public của Stroke thay đổi; dùng domain mà client/service được cấp quyền có thể truy cập. |
| `MELIDATA_TENANT_ID` | Khi Melidata dùng tenant khác `development`; đặt đúng cơ sở y tế được cấp quyền. |
| `HACED_BIND_HOST`, `HACED_PORT` | Khi cần đổi cổng hoặc mở truy cập trực tiếp qua mạng. Giữ `127.0.0.1` nếu reverse proxy cùng host chuyển tiếp vào Stroke. |

File `.env` local có thể dùng `MELIDATA_BASE_URL=http://melidata:3200` với stack shared và `STROKE_PUBLIC_BASE_URL=http://localhost:8888`. Git bỏ qua file `.env`; trên server khác tạo từ `.env.example`. Khi sửa `.env`, chạy lại Compose có `--env-file stroke_inference/.env` để cập nhật cấu hình container. Melidata production yêu cầu token người dùng từ FE cho thao tác công bố; `MELIDATA_ACCESS_TOKEN` không thay thế token người dùng này.

Production truyền Bearer token người dùng có audience/quyền Melidata. FE tích hợp qua `window.getMeliAccessToken()` (async được hỗ trợ) hoặc `window.MELI_ACCESS_TOKEN`, tùy chọn `window.MELI_TENANT_ID`. Không có token cố định trong HTML. Cấu hình scopes/client policies và ranh giới auth ở [hướng dẫn Melidata](../melidata/docs/shared-records/IMPLEMENTATION.md#5-cấu-hình-domain-auth-và-quyền). Local override chạy development/auth-disabled; đây không phải cấu hình production.

Docker tắt access log của Uvicorn và request log Nginx cho `/v1/` vì URL tìm kiếm có thể chứa tên/mã bệnh nhân; worker chỉ log job id/loại lỗi. Nếu đặt gateway phía ngoài, giữ cùng nguyên tắc không log query/body/token của API lâm sàng.

### API chuyên biệt

| API | Ý nghĩa |
|---|---|
| `GET /v1/melidata/status` | Cho FE biết đã bật liên thông |
| `GET /v1/melidata/patients?identifier=...` hoặc `?name=...` | Search Patient qua Melidata |
| `POST /v1/stroke/context` | Preview input đã adapter và context_digest/warnings |
| `POST /v1/stroke/predict-from-record` | Lấy lại context, infer và lưu assessment nghiệp vụ |
| `POST /v1/assessments/{id}/publish` | Người dùng chấp nhận công bố vào Melidata |
| `GET /v1/assessments/{id}/input-snapshot` | Đọc snapshot qua quyền/tenant hiện tại |

Body cho context và predict-from-record (thay id từ API tìm Patient):

```json
{
  "patient_ref": "Patient/REPLACE_ID",
  "index_time": "2024-01-15T09:00:00+07:00",
  "time_policy": "source_as_of"
}
```

FE có thể gửi thêm `expected_context_digest` nhận từ preview để từ chối bằng 409 nếu nguồn/mapping thay đổi. Predict hỗ trợ `Idempotency-Key`; dùng lại cùng key với intent khác trả 409. Nút dự đoán từ hồ sơ dùng dữ liệu Melidata; sửa form là đầu vào thử nghiệm cho nút **Phân tích dữ liệu**, không sửa hồ sơ nguồn.

Publish chấp nhận kết quả AI gốc hoặc phần duyệt của bác sĩ. Body cũ vẫn dùng được để lưu nguyên kết quả AI:

```json
{"accepted": true}
```

Giao diện có vùng **Duyệt kết quả trước khi lưu**: sửa điểm từng horizon trong khoảng 0–1 và nhập nhận định. Khi đổi điểm, phải ghi lý do. Ví dụ với checkpoint hiện tại có ba horizon:

```json
{
  "accepted": true,
  "review": {
    "horizons": [
      {"label": "stroke_7d", "score": 0.12},
      {"label": "stroke_30d", "score": 0.28},
      {"label": "stroke_90d", "score": 0.46}
    ],
    "note": "Ví dụ giả lập: bác sĩ hiệu chỉnh điểm sau khi xem xét hồ sơ."
  }
}
```

`review.horizons` phải có đúng toàn bộ label của `prediction.horizons`, mỗi label một lần. Backend kiểm tra điểm hữu hạn trong 0–1, lấy horizon/ngày/ngưỡng và điểm AI gốc từ assessment, lấy người duyệt từ phiên truy cập. Giá trị đã duyệt là điểm nhận định; không tự coi là xác suất đã hiệu chuẩn. Các thang điểm đối chiếu và phần giải thích vẫn dựa trên dữ liệu/model gốc.

Database Stroke lưu review tại `publications.review_json`, gồm điểm AI gốc, điểm sau duyệt, nhận định, người và thời điểm duyệt. `assessments.result_json` và `assessment_horizons` giữ đầu ra model gốc. `GET /v1/assessments/{id}` trả thêm `review` (`null` nếu chưa có).

Khi công bố, Melidata nhận Observation `*-model-score` cho điểm AI gốc; Observation `*-reviewed-score` cho điểm sau duyệt, dẫn xuất từ điểm gốc và DocumentReference `ai-clinician-review`. RiskAssessment dùng nội dung đã duyệt, có nhận định và basis tới các kết quả liên quan. DocumentReference chứa JSON review cùng đầu ra AI, định danh người duyệt và thời điểm duyệt; Provenance vẫn do Melidata tạo. Dùng các resource/profile đã có và policy publisher hiện tại.

Review được chốt cùng publication intent ngay lần bấm lưu đầu tiên. Retry phải giữ nguyên nội dung; đổi điểm/nhận định sau khi đã chốt trả `409`. Giao diện khóa phần duyệt sau khi chốt và cho phép thử lưu lại nếu mất kết nối. Muốn có nhận định mới sau khi đã lưu thì tạo đánh giá mới; luồng sửa resource đã công bố chưa có trong màn hình này.

Với assessment nhập tay/file chưa gắn hồ sơ, gửi thêm `patient_ref`; mã bệnh nhân phải khớp FHIR id hoặc identifier của Patient. FE chọn hồ sơ trước khi bấm lưu. Kết quả gồm `publication.status=published` và receipt. Nếu mất kết nối, bấm lại để retry intent đã lưu; kể cả Melidata đã commit cũng không tạo đôi. Retry pending phải do cùng actor, dùng token còn hiệu lực; không có worker giữ token để tự công bố.

Melidata lưu model Device, input DocumentReference, score Observation, RiskAssessment theo horizon, các comparator tính được và Provenance do server tạo. Score checkpoint hiện tại chưa hiệu chuẩn, vì vậy RiskAssessment không gán probabilityDecimal; số thô nằm trong Observation. Không tạo chẩn đoán xác nhận. Snapshot/reference và toàn bộ payload có cấu trúc được lưu PostgreSQL, không ghi artifacts file.

Adapter chỉ nhận lượt khám kết thúc trước index_time; Observation có thời gian trong visit; lab từ coding nội bộ/mapping đã duyệt và đơn vị chuẩn (có alias tương đương như s/sec, không tự đổi mmol/L). Thiếu/đơn vị sai bị bỏ qua và có warning. Note dùng text/plain tiếng Việt inline, không tự tải attachment URL. Patient cần birthDate đầy đủ; không có ICD không được xem là xác nhận bệnh âm tính.

## Chạy bằng Docker Compose

Từ thư mục gốc repo:

```bash
docker compose -f stroke_inference/compose.yaml up --build -d
docker compose -f stroke_inference/compose.yaml ps
curl http://localhost:8888/health/ready
```

Mở **`http://localhost:8888/`** để dùng giao diện. Trang cũng có tại `http://localhost:8888/MELIStroke.html`; các endpoint API vẫn ở `http://localhost:8888/v1/...` và Swagger tại `http://localhost:8888/docs`. Không cần chạy thêm web server cho HTML.

Compose chạy PostgreSQL, API, worker xử lý upload/giải thích và Nginx phục vụ giao diện. Nginx chuyển tiếp `/v1`, `/health` và tài liệu API đến FastAPI trong mạng Docker. Dữ liệu PostgreSQL nằm trong named volume `stroke_postgres_data`, được giữ lại khi cập nhật container. Nếu Compose cũ đang chạy, `up --build -d` sẽ thay API/web/worker nhưng **không xóa** cơ sở dữ liệu.

Trước khi build, đặt bản PhoBERT-v2 local vào `stroke_inference/models/phobert-base-v2/`, gồm `config.json`, `pytorch_model.bin`, `tokenizer.json`, `vocab.txt` và `bpe.codes`. Bản hiện dùng từ `vinai/phobert-base-v2`, revision `86cd7fd4c148980922ac11a2cf5e257f2ba639e1`; lưu kèm `LICENSE` và `README.md` để giữ thông tin nguồn. Docker copy các file vào image và kiểm tra load model/tokenizer không có mạng; không cần token hoặc kết nối Hugging Face khi build hay chạy. Khi chuyển sang server khác, phải mang theo thư mục này cùng checkpoint được mount từ `results/haced/stroke_internal_admission_v3/HACED_Internal_Admission_PhoBERT_Scratch_5Fold/models` trên host. Build vẫn có thể cần mạng để tải base image và các gói Python.

Mặc định cổng web chỉ bind vào `127.0.0.1:8888`. Khi cần hệ thống khác truy cập qua mạng, cấu hình `HACED_BIND_HOST=0.0.0.0` và `HACED_PORT` theo môi trường, rồi trỏ menu của hệ thống đó đến URL trang. Các link sang sản phẩm MELI khác trong template vẫn là link tương đối; cần thay bằng URL thật khi kết nối điều hướng liên sản phẩm.

UI dùng thiết kế [`assets/MELIStroke_Standalone.html`](assets/MELIStroke_Standalone.html) làm nguồn cho header, navigation, màu và font nhúng (Nunito Sans, Plus Jakarta Sans, Poppins). Builder ghép `ui/stroke_main.html`, `ui/stroke_integration.css`, `ui/stroke_integration.js` vào template và loại logic risk/chart giả lập. Form và kết quả sử dụng API thật; các script menu, tài khoản và kéo thả file của thiết kế được giữ lại. Font được nhúng nên không cần Google Fonts. Không sửa tay `ui/MELIStroke.html`, vì đây là file sinh tự động. Khi chuyển code sang server khác cần mang theo cả template trong `assets/`.

Khối tải/phân tích file nằm gọn bên phải ba bước đánh giá trên desktop; màn hình nhỏ tự xếp xuống dưới. Lịch sử thăm khám dùng toàn bộ chiều ngang. Mã bệnh nhân/thời điểm dự đoán nằm trong **Hồ sơ bệnh nhân**; khi chọn hồ sơ đã có, mã được lấy từ lựa chọn và ẩn ô nhập mã riêng. Mỗi lần khám có button mũi tên **Thu gọn/Mở rộng** bên cạnh **Xóa lần khám**, hỗ trợ bàn phím và giữ nguyên dữ liệu khi đóng.

Để cập nhật bản giao diện và phần duyệt trên server Stroke, chạy tại thư mục gốc repo:

```bash
docker compose --env-file stroke_inference/.env -f stroke_inference/compose.yaml up -d --build --wait
```

API/worker tự áp dụng migration `003_clinician_review.sql` khi khởi động, thêm cột nullable cho review và tương thích publication cũ. Đây là thay đổi phía Stroke; service Melidata tiếp tục nhận bundle qua endpoint publication hiện có.

Để cập nhật riêng giao diện trên hệ thống đang chạy:

```bash
docker compose -f stroke_inference/compose.yaml up --build -d --no-deps stroke-web
```

Lệnh này chỉ rebuild/recreate web, API và checkpoint đang phục vụ được giữ nguyên. File HTML đơn để bàn giao được tạo bằng `python3 stroke_inference/ui/build_html.py`; Docker cũng tự chạy builder này khi build web.

## Thử API

Body mẫu có hai visit, lab thực theo visit và thông tin bổ sung cho các thang điểm: [`examples/assessment_multivisit.json`](examples/assessment_multivisit.json).

```bash
curl -sS -X POST http://localhost:8888/v1/assessments \
  -H 'Content-Type: application/json' \
  --data-binary @stroke_inference/examples/assessment_multivisit.json
```

Response có `assessment_id`, `prediction.horizons[]`, `comparators[]`, `trends[]`, `data_summary` và `explanation.status`. Lấy lại kết quả qua `GET /v1/assessments/{assessment_id}`. `GET /v1/schema` cung cấp lab/horizon, nhãn tiếng Việt, trường form, cột CSV/XLSX và các khoảng tham chiếu trong catalog PostgreSQL. Tài liệu tương tác: `http://localhost:8888/docs`.

Gửi file JSON/CSV/XLSX:

```bash
curl -sS -F file=@stroke_inference/examples/assessment_multivisit.json \
  http://localhost:8888/v1/assessments/file
```

API trả `job_id`; gọi `GET /v1/jobs/{job_id}` đến khi `status=completed`, rồi mở `assessment_ids[]` bằng API lấy assessment. JSON có thể chứa một object, mảng object hoặc `{ "records": [...] }`; JSONL cũng được hỗ trợ. CSV/XLSX dùng **một hàng cho một visit**, gộp các hàng theo `(patient_id,index_time)`. Các ô `diagnoses_icd`, `labs`, `clinical_context`, `omr`, `medications`, `notes_vi` nhận JSON. Có thể dùng `notes_vi_discharge` và `notes_vi_radiology` làm cột riêng. Các cột bắt buộc: `patient_id,index_time,admit_time,discharge_time,age,sex`. Các cột `notes` tiếng Anh cũ bị từ chối rõ ràng. Xem `GET /v1/schema` để biết toàn bộ cột. Lỗi parse/validation trả 422; file quá lớn hoặc quá nhiều assessment trả 413.

### Bộ file mock để thử import và giao diện

Ba file [`mock_8_visits.json`](examples/mock_8_visits.json), [`mock_8_visits.csv`](examples/mock_8_visits.csv) và [`mock_8_visits.xlsx`](examples/mock_8_visits.xlsx) chứa **cùng một bệnh nhân giả lập** với 8 visit, mỗi visit có đủ 15 lab theo đơn vị chuẩn của model, ICD, hai kênh note tiếng Việt gốc, thời gian note, thuốc, OMR, ngữ cảnh và các trường lâm sàng cho ba thang điểm đối chiếu. `index_time` là `2180-12-01T09:00:00`, sau visit cuối. CSV/XLSX có 8 hàng dữ liệu, một hàng cho mỗi visit; các ô danh sách/object dùng JSON. Khoảng tham chiếu và dữ liệu lâm sàng trong bộ này chỉ để thử giao diện, không phải ngưỡng áp dụng cho người bệnh thực.

Trong giao diện `MELIStroke.html`, chọn một trong ba file ở mục **Tải dữ liệu lên**, rồi bấm **Phân tích file**. Hoặc thử API trực tiếp:

```bash
curl -sS -F file=@stroke_inference/examples/mock_8_visits.csv \
  http://localhost:8888/v1/assessments/file
```

Thay `.csv` bằng `.xlsx` hoặc `.json` để thử hai định dạng còn lại. API trả một `job_id`; xem `GET /v1/jobs/{job_id}` để lấy `result_json.assessment_ids[0]`, rồi xem `GET /v1/assessments/{assessment_id}`. Nếu cần tạo lại cả ba file từ cùng nguồn, chạy `python stroke_inference/examples/generate_mock_8_visits.py` trong môi trường đã cài `openpyxl`.

Yêu cầu giải thích cho một assessment đã có:

```bash
curl -sS -X POST http://localhost:8888/v1/assessments/ASSESSMENT_ID/explanation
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

Khi bật MELIDATA_BASE_URL, các API dữ liệu xác minh quyền/tenant qua Melidata; snapshot/trend/assessment đòi đủ quyền đọc nguồn. Publication đòi delegated human token. Khi để URL trống, chế độ standalone cũ vẫn không có đăng nhập, cần bảo vệ ở gateway. Trang đăng nhập/dashboard thuộc portal MELICARE, không nằm trong image này. `MELIDATA_ACCESS_TOKEN` tùy chọn chỉ dành cho backend read được bảo vệ riêng, không thay auth người dùng. Chỉ cần `HACED_CORS_ORIGINS` nếu FE khác origin gọi trực tiếp.

## Kiểm tra

```bash
python3 -m compileall -q stroke_inference
docker compose -f stroke_inference/compose.yaml config --quiet
```

Các test API, import file và insight nằm trong `stroke_inference/tests`. Trong môi trường đã cài `requirements.txt` và pytest, chạy `python -m pytest -q stroke_inference/tests`. Để kiểm tra đầy đủ với checkpoint, chạy API Docker, gửi body mẫu và xác nhận `GET /v1/assessments/{id}` trả cùng kết quả đã lưu.
