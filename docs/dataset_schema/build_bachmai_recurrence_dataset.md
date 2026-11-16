# Build hai dataset tái phát đột quỵ Bạch Mai

## Phạm vi và hợp đồng dữ liệu

Một nguồn encounter sạch, một bảng nhãn, hai tập mẫu; chưa chia train/validation/test, chưa gán fold, chưa cân bằng lớp và không có nhãn theo horizon. Nguồn là JSON khử định danh BN1–BN4; Excel và JSON gốc không được đọc.

| Task | Input | Nhãn đích |
|---|---|---|
| `current_encounter_diagnosis` | Các trường đánh giá của lượt hiện tại; không dùng chẩn đoán cuối, tóm tắt toàn đợt hoặc kết quả ra viện | Tái phát tại lượt hiện tại: `1`; tiên phát hoặc lượt không có đột quỵ mới được bằng chứng hỗ trợ: `0` |
| `history_to_current_recurrence` | Chuỗi lượt trước đã kết thúc **trước** thời điểm bắt đầu lượt đích, cùng bệnh nhân | Cùng nhãn lượt đích, không phải biến cố trong một horizon tương lai |

Nhãn chưa xác định giữ `null` và không trở thành mẫu học nhị phân. Xác nhận BN1–BN3 là người từng/đang có đột quỵ chỉ nằm ở audit, không gán nhãn hay đưa vào input. Không bắt buộc thu được hồ sơ đột quỵ trước đó nếu bệnh án hiện tại đã ghi tiền sử đủ rõ; nhưng task lịch sử vẫn phải có ít nhất một lượt trước thực sự được thu thập.

Các hồ sơ cùng ngày khởi phát, chồng thời gian mà chưa có bằng chứng khởi phát mới, hoặc sao chép nội dung khởi phát đáng kể được giữ để rà soát và không tạo mục tiêu tái phát độc lập. Khoảng cách số ngày tự nó không xác nhận hay phủ định tái phát.

## Chạy toàn bộ dữ liệu

Chạy từ thư mục gốc repository. Các lệnh dưới đây dành cho người vận hành; smoke không tự kích hoạt một lần chạy full.

```bash
conda activate mimiciv
set -euo pipefail

# 1. Đối soát toàn bộ nguồn, tạo snapshot và task LLM. Không gọi mô hình.
python -u tools/build_bachmai_recurrence_dataset.py prepare \
  --source-root data/raw/BachMai \
  --work-dir results/bachmai_recurrence_v2_2_3/prepared

# 2. Tái sử dụng cache tương thích; chỉ gọi LLM cho phần còn thiếu.
python -u tools/enrich_bachmai_dataset.py \
  --tasks results/bachmai_recurrence_v2_2_3/prepared/llm_tasks.jsonl \
  --cache-dir results/bachmai_selective_llm_cache \
  --retry-failed

# 3. Xem trạng thái. Bước build tiếp theo tự kiểm tra đầy đủ, không dựa vào log.
python tools/enrich_bachmai_dataset.py \
  --tasks results/bachmai_recurrence_v2_2_3/prepared/llm_tasks.jsonl \
  --cache-dir results/bachmai_selective_llm_cache \
  --status

# 4. Dựng hai dataset bằng cache đã hoàn tất; không gọi LLM.
python -u tools/build_bachmai_recurrence_dataset.py build \
  --work-dir results/bachmai_recurrence_v2_2_3/prepared \
  --llm-cache results/bachmai_selective_llm_cache \
  --output-dir data/clean/bachmai_recurrence/v2_2_3
```

Tool LLM dùng lại cơ chế đã triển khai: ngân sách thinking giới hạn, đầu ra JSON theo schema, kiểm tra context mà không cắt bằng chứng, retry lỗi HTTP tạm thời, một nhánh fallback JSON trực tiếp và cache có khóa ghi. Không tự vá nội dung hoặc điền kết luận để đánh dấu hoàn tất. API key lấy từ môi trường hoặc cấu hình serving cục bộ như tool enrichment hiện tại; không ghi key vào dataset hay lệnh chạy.

Nếu bước 2 dừng do lỗi, chạy lại **bước 2 với cùng task list và cache**; kết quả đã hoàn tất được giữ. Không cần tăng token thủ công ngay từ đầu. Build từ chối cache thiếu, lỗi, sai hash/protocol, nhiều kết quả hoàn tất cho cùng task, thiếu/trùng biến hoặc kết luận lưu khác JSON phản hồi gốc. Phản hồi `Unknown` đầy đủ là hoàn tất kỹ thuật, nhưng không biến thành nhãn âm.

Thư mục chuẩn bị và dataset là phiên bản bất biến: công cụ từ chối ghi đè thư mục có nội dung. Khi đổi code hoặc bổ sung nguồn, dùng tên phiên bản mới; chuẩn bị lại rồi tái sử dụng phần cache vẫn tương thích. Không sửa thủ công snapshot, task list hoặc nhãn đã xuất. Danh mục nguồn hiện khai báo BN1–BN4; thêm BN5 phải đăng ký nguồn, xác nhận ngữ nghĩa và chính sách khử định danh. Không tự áp dụng xác nhận của bác sĩ về BN1–BN3 cho đợt mới.

Để tạo bản rule làm mốc, chạy riêng sau bước 1:

```bash
python -u tools/build_bachmai_recurrence_dataset.py build \
  --work-dir results/bachmai_recurrence_v2_2_3/prepared \
  --mode rules-only \
  --output-dir data/clean/bachmai_recurrence/v2_2_3_rules
```

## Smoke có giới hạn

Giới hạn được áp dụng **trước khi mở JSON**, không phải xử lý hết rồi lấy một ít mẫu. Một file có thể chứa nhiều JSON object, nên cần đọc quy mô thực tế trong manifest.

```bash
python tools/build_bachmai_recurrence_dataset.py prepare \
  --source-root data/raw/BachMai \
  --work-dir results/bachmai_recurrence_smoke_v2_2_3/prepared \
  --max-files-per-source 24

python tools/build_bachmai_recurrence_dataset.py build \
  --work-dir results/bachmai_recurrence_smoke_v2_2_3/prepared \
  --llm-cache results/bachmai_selective_llm_cache \
  --output-dir results/bachmai_recurrence_smoke_v2_2_3/enriched
```

Nếu smoke có task chưa nằm trong cache, chạy enrichment bằng **task list smoke**, có thể dùng thêm `--limit 2` để thử tối đa hai task; build enriched vẫn yêu cầu đủ task của toàn bộ scope smoke. Manifest luôn đánh dấu `scope: smoke`, không trình bày thành dataset full.

## Đầu ra và cách đọc an toàn

```text
data/clean/bachmai_recurrence/v2_2_3/
├── dataset_manifest.json
├── encounters.jsonl.gz
├── patients.jsonl
├── encounter_labels.jsonl
├── feature_views/
│   ├── diagnosis_assessment.jsonl.gz
│   └── history_completed.jsonl.gz
├── tasks/
│   ├── current_encounter_diagnosis/samples.jsonl
│   └── history_to_current_recurrence/samples.jsonl
└── audit/
    ├── summary.json
    ├── validation.json
    ├── eligibility.jsonl
    └── restricted/
```

`encounters` giữ các khối modalities và dữ liệu nguồn đã chuẩn hóa. `encounter_labels` giữ nhãn, loại nhãn âm, lý do chưa rõ và ID bằng chứng. `samples` chỉ định lượt input, lượt đích, nhãn dùng chung và `cv_group_id = patient_id`. Các ID và metadata nhãn không phải predictor.

Dùng loader thay vì đưa nguyên JSON sample hay toàn bộ encounter vào model:

```python
from src.bachmai_recurrence.dataset import iter_samples

for sample in iter_samples(
    "data/clean/bachmai_recurrence/v2_2_3",
    "history_to_current_recurrence",
):
    inputs = sample["inputs"]       # Chuỗi modalities và khoảng cách thời gian.
    y = sample["label"]             # Supervision tách khỏi input.
    group = sample["metadata"]["cv_group_id"]
```

Loader mặc định kiểm tra checksum và chỉ lấy encounter được sample cho phép; loại ID bản ghi và provenance khỏi clinical payload. Cross-validation sau này phải gom toàn bộ mẫu của cùng bệnh nhân vào một fold. Vocabulary, scaling, imputation, chọn đặc trưng và cân bằng lớp chỉ fit trong training fold.

## Giới hạn cần giữ khi dùng dữ liệu

- **Input chẩn đoán:** phiên bản `assessment_content_filtered_proxy_v2` lấy tiền sử, lý do vào viện, bệnh sử và khám từ trường tương ứng. Loại kết luận tiên phát/tái phát hiện tại được nhận diện trong các trường này. Do thiếu timestamp từng mục và có thể có nội dung hồi cứu, chưa chứng nhận đây là snapshot chính xác tại nhập viện.
- **Input lịch sử:** dùng proxy lượt trước đã ra viện; không khẳng định đã loại được mọi chỉnh sửa hoặc ghi chú nhập muộn. Ngày chỉ chính xác đến ngày không được nâng thành timestamp để quyết định thứ tự nghiêm ngặt. Các lượt thiếu giờ cần thiết không làm input lịch sử.
- **Modalities:** giữ 12 khối theo cấu trúc đích, kèm trạng thái thiếu. Text xét nghiệm/hình ảnh hỗn hợp được bảo toàn theo modality liên quan; không biến giá trị lab đại diện của report thành chuỗi phép đo. Sinh hiệu chưa rõ thời điểm được giữ trong encounter/lịch sử, chưa đưa vào input chẩn đoán chính. Không tự điền modality thiếu.
- **Nhãn:** là trích xuất bằng chứng tự động, chưa được bác sĩ adjudicate. Rà soát cả nhãn rule, phần LLM bổ sung, các loại nhãn âm và các ca nghi cùng biến cố; hoàn tất request không chứng minh chính xác lâm sàng.
- **Chọn mẫu:** mẫu BN1–BN4 và lịch sử thu thập chưa đầy đủ; dataset này phục vụ hai bài toán trên các lượt quan sát được, không mặc nhiên cho phép suy ra nguy cơ quần thể hay nguy cơ tái phát theo thời gian.

## Kiểm tra phần mềm

```bash
python -m pytest \
  tests/test_bachmai_recurrence.py \
  tests/test_bachmai_recurrence_v2.py \
  tests/test_bachmai_v2.py \
  tests/test_bachmai_analysis.py -q

ruff check src/bachmai_recurrence \
  tools/build_bachmai_recurrence_dataset.py \
  tests/test_bachmai_recurrence.py
```

Dataset chỉ được công bố sau khi kiểm tra nhãn, liên kết bệnh nhân, thứ tự thời gian, input được phép và checksum thành công. Viết vào thư mục tạm rồi đổi tên sau khi hoàn tất, nên lỗi giữa chừng không tạo thư mục dataset có trạng thái thành công giả.

## Kiểm tra sau build full

```bash
python -u tools/audit_bachmai_recurrence_dataset.py \
  --dataset-dir data/clean/bachmai_recurrence/v2_2_3 \
  --prepared-dir results/bachmai_recurrence_v2_2_3/prepared \
  --llm-cache results/bachmai_selective_llm_cache \
  --output-dir results/bachmai_recurrence_v2_2_3/quality_audit \
  --regression-cases results/bachmai_recurrence_v2_2_3/restricted/regression_cases.json
```

Audit đọc toàn bộ dataset, kiểm tra hash nguồn/snapshot/đầu ra, cache và bằng chứng nguyên văn, nạp mọi mẫu qua loader, kiểm tra liên kết bệnh nhân, thứ tự và ngày kết thúc lượt lịch sử. Audit không sửa nhãn hay gọi mô hình. Mã thoát khác 0 nếu một kiểm tra bắt buộc thất bại.

Phiên bản **2.2.3** đã thêm các kiểm soát ngữ nghĩa:

- Tách tiền sử và đợt hiện tại trong cùng đoạn; không lấy tên trường tiền sử hay xác nhận BN1–BN3 làm bằng chứng đủ cho tái phát.
- Thời điểm khởi phát phải gắn với chính triệu chứng thần kinh mới trong diễn biến bệnh; không ghép thời điểm của một chấn thương/triệu chứng khác với liệt cũ ở phần khám.
- Nhãn dương cần cả bằng chứng đột quỵ hiện tại và đột quỵ trước đó/diễn đạt tái phát được hỗ trợ. Nhận diện phủ định ghép như “không yếu liệt”, nghi ngờ viết tắt như “TD”, và giới hạn từ chỉ thời gian trong phạm vi từng chẩn đoán.
- Giữ chưa xác định với PHCN/điều trị tiếp diễn chưa rõ đợt mới, xung đột chẩn đoán cuối hoặc tiền sử có thể mô tả cùng đợt đang điều trị tại tuyến trước.
- Chẩn đoán cuối chỉ có đột quỵ cũ, MRI không có tổn thương mới hoặc chỉ có tổn thương bán cấp chưa xác định đợt riêng không tạo nhãn tái phát; tái khám có triệu chứng mới/nặng lên không mặc nhiên là nhãn âm. Các ca này cần thẩm định.
- Không chọn một phiên bản ngày có vẻ hợp lý để thay ngày mâu thuẫn. Redact ngày tuyệt đối chưa kiểm chứng trong predictor, giữ nguyên nguồn và dấu vết xung đột trong canonical/audit.
- Loại bản tóm tắt toàn đợt bị sao chép vào `clinicalSigns`, phần diễn biến ra viện, điểm mRS ra viện và điều trị hiện tại khỏi view chẩn đoán. View này vẫn là proxy vì nguồn thiếu timestamp từng mục.
- Cache LLM tương thích được tái sử dụng như **đề xuất có bằng chứng** và kiểm tra lại dưới logic mới. Kết luận rule cũ không được nhập lại làm nhãn; đề xuất LLM không đủ hỗ trợ giữ ở audit, không ép thành nhãn.
- Xuất riêng câu bằng chứng cho tiên phát/tái phát được ghi rõ; bảo toàn nguồn và các phiên bản khác nhau. Không sửa nhãn bằng tay để vượt kiểm tra.

**260 test passed** cho builder và hồi quy pipeline phân tích; Ruff check và format check đạt. Các test bao gồm phản ví dụ lâm sàng, thời gian, rò rỉ input, cache hỏng/thiếu, CLI và tính toàn vẹn đầu ra. Test phần mềm không phải đo độ chính xác lâm sàng.

Kết quả full và đối chiếu bản v1 xem [kết quả build](../../results/bachmai_recurrence_v2_2_3/release_report_vi.md); các kiểm tra chi tiết ở [audit summary](../../results/bachmai_recurrence_v2_2_3/quality_audit/summary.json). Dùng `v2_2_3` làm bản dữ liệu hiện hành; các bản v1 và ứng viên v2 đã được xóa theo yêu cầu; bảng đối chiếu và hồ sơ audit lịch sử vẫn được lưu.
