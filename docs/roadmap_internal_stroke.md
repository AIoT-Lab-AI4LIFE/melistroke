# Lộ trình enhance AI dự đoán stroke từ lịch sử encounter Bạch Mai

Cập nhật: **22/10/2026**. Trạng thái implement/test và hiệu quả thực nghiệm được ghi riêng; qua smoke test không có nghĩa đã cải thiện dự đoán.

## 1. Mục tiêu và quyết định nền

Mục tiêu là cải thiện khả năng dự đoán thực sự trên dữ liệu hiện có: phân biệt người có/không có biến cố, giảm bỏ sót ở nhóm có tiền sử đột quỵ, đặt đúng horizon và tạo score có ý nghĩa để thử nghiệm ứng dụng. Không coi tăng F1 do đổi cutoff là đã cải thiện năng lực xếp hạng của model.

Lộ trình được gom thành **4 module lớn**. Mỗi module giải quyết một câu hỏi nghiên cứu/engineering có thể kiểm chứng; các cấu hình đối chứng bên trong module không phải những lộ trình độc lập.

Các quyết định giữ ổn định:

- Điểm xuất phát cho nhánh tiếng Việt là **HACED–PhoBERT scratch**, dùng note tiếng Việt gốc; không đưa bản dịch tiếng Anh vào các biến thể enhance của nhánh này.
- Giữ nguyên dữ liệu, checkpoint và kết quả cũ để tái lập. Không sửa nhãn/cohort âm thầm rồi so metric mới với metric trên dữ liệu cũ.
- Thí nghiệm chính tiếp tục là **5-fold theo bệnh nhân**. Một bệnh nhân không được xuất hiện ở cả train/validation/test trong cùng fold.
- Không đặt điều kiện phải thu thập thêm dữ liệu để bắt đầu. Không bịa labs, thuốc, triệu chứng, timestamp hoặc khoảng theo dõi.
- Giữ nhãn phenotype encounter dạng Boolean. Thiếu bằng chứng về outcome hoặc thời điểm được thể hiện bằng audit/mask phù hợp, không ép thành negative đã xác nhận.
- Admission và postdischarge là **hai bài toán khác nhau**. Kết quả của bài toán này không được dùng làm bằng chứng model tốt hơn trên bài toán kia.
- Chưa thay model trong `stroke_inference/` hoặc triển khai lâm sàng trong các module thử nghiệm này.

## 2. Trạng thái hiện tại và mốc đối chứng

### 2.1. Những gì đã có

| Thành phần | Trạng thái xác nhận | Bằng chứng/ghi chú |
|---|---|---|
| Cohort admission-v3 | Đã có dữ liệu và kết quả | [Manifest](../data/internal_stroke_admission_v3/cohort_manifest.md); 2.579 mẫu / 1.466 bệnh nhân trong tập được đánh giá sau khi bỏ mẫu không có horizon quan sát được |
| HACED–PhoBERT admission, 5 fold | Đã có kết quả | [Summary gốc](../results/haced/stroke_internal_admission_v3/HACED_Internal_Admission_PhoBERT_Scratch_5Fold/final_summary.json) |
| Tuning F1 trên validation từng fold/horizon | Đã có kết quả | [Summary sau tuning](../results/haced/stroke_internal_admission_v3/HACED_Internal_Admission_PhoBERT_F1ThresholdTuned_5Fold/tuned_test_summary.json); không thay đổi ranking |
| Phân tích lỗi, subgroup, can thiệp checkpoint và XAI | Đã có báo cáo | [HTML có hình](../results/haced/stroke_internal_admission_v3/HACED_Internal_Admission_PhoBERT_F1ThresholdTuned_5Fold/error_analysis/report.html), [Markdown](../results/haced/stroke_internal_admission_v3/HACED_Internal_Admission_PhoBERT_F1ThresholdTuned_5Fold/error_analysis/report.md) |
| Cohort postdischarge-v3.1 | Đã có artifact và hồ sơ repair/audit | [Manifest](../data/internal_stroke_postdischarge_v3_1/cohort_manifest.md), [Outcome review](../data/internal_stroke_postdischarge_v3_1/outcome_review.json); không cần đề xuất build mới từ số 0 |
| HACED postdischarge-v3.1: zero-shot, finetune, scratch | Đã có summary 5 fold | [Zero-shot](../results/haced/stroke_internal_postdischarge_v3_1/HACED_Internal_PostdischargeV3_1_ZeroShot_5Fold/final_summary.json), [Finetune](../results/haced/stroke_internal_postdischarge_v3_1/HACED_Internal_PostdischargeV3_1_Finetune_5Fold/final_summary.json), [Scratch](../results/haced/stroke_internal_postdischarge_v3_1/HACED_Internal_PostdischargeV3_1_Scratch_5Fold/final_summary.json) |

“Đã có artifact/kết quả” không có nghĩa mọi giả thuyết lâm sàng đã được xác minh. M1 và M2 đã có kết quả full và phân tích; M2R là vòng tiếp theo, chưa có kết quả full hoặc chứng nhận lâm sàng cho cohort.

### 2.2. Mốc định lượng của admission–PhoBERT

AUROC/AP dưới đây là trung bình trong từng fold rồi lấy trung bình 5 fold. Các số confusion/precision/recall/F1 OOF là gộp prediction test, chỉ lấy `label_mask=1`; không trộn hai cách tổng hợp.

| Horizon | Mẫu quan sát được | Dương | Prevalence | AUROC mean fold | AP mean fold | F1 gộp OOF sau tuning | Recall gộp OOF | FPR gộp OOF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 ngày | 2.579 | 442 | 17,1% | 0,689 | 0,328 | 0,360 | 47,1% | 23,7% |
| 30 ngày | 2.109 | 489 | 23,2% | 0,680 | 0,403 | 0,421 | 56,4% | 33,6% |
| 90 ngày | 1.023 | 558 | 54,5% | 0,657 | 0,699 | 0,688 | 83,3% | 70,5% |

Macro AUROC hiện tại là 0,675; macro AP là 0,477. Macro F1 mean fold tăng từ 0,299 ở cutoff 0,5 lên 0,486 sau tuning; đây là thay đổi quyết định phân loại, không phải cải thiện AUROC/AP. Ở 90 ngày, F1 gộp OOF của baseline luôn đoán dương khoảng 0,706, cao hơn F1 model đã tuning; vì vậy không dùng riêng F1 dài hạn để kết luận model tốt.

### 2.3. Insights dẫn đường, không phải kết luận nhân quả

| Bằng chứng đã quan sát | Hệ quả đối với lộ trình |
|---|---|
| Thay `index_time` thêm 90 ngày, giữ nguyên history, thì tensor dự đoán vẫn giống hệt | Module 1 phải đưa thời gian từ history đến index vào predictor |
| 56,7% mẫu chỉ có một encounter lịch sử | Module 2 phải hoạt động tốt ở trường hợp lịch sử ngắn, không giả định mọi mẫu đều có trend |
| 66,7% mẫu không có labs cấu trúc trong lịch sử; 89,1% có SBP ở encounter lịch sử cuối | Khai thác vitals sẵn có và missingness; không trông chờ imputation tạo ra tín hiệu không có thật |
| Nhóm từng có encounter acute stroke chiếm khoảng 69–71% FN; recall 7 ngày trong nhóm là 24,8% | Module 2 tập trung phân biệt tái khám ổn định với biến cố mới trong cùng nhóm bệnh sử |
| Bỏ note làm AP 30 ngày giảm từ 0,403 xuống 0,318; bỏ riêng ICD/labs/demo ảnh hưởng tăng thêm nhỏ | Kiểm tra fusion và shortcut văn bản; chưa được kết luận modality cấu trúc vô ích |
| Event ngay tại index chiếm 95,7% / 86,5% / 75,8% số dương ở 7/30/90 ngày | Giữ rõ ý nghĩa admission; module postdischarge có đối chứng riêng |
| Zero nhánh acute/chronic làm score/cutoff behaviour thay đổi nhiều hơn ranking | Cần ablation có training lại để kết luận giá trị kiến trúc, không dựa riêng vào zero nhánh ở inference |

“Từng có acute stroke” ở đây là có encounter lịch sử được gắn phenotype acute; nhóm còn lại không đồng nghĩa chưa từng đột quỵ trong đời. Chênh recall giữa nhóm còn đi cùng chênh FPR và case mix.

## 3. Bản đồ module và thứ tự thực hiện

| Module | Phạm vi | Trạng thái | Ưu tiên/điều kiện |
|---|---|---|---|
| **M1 — Nền dữ liệu lâm sàng và đầu vào thời gian/cấu trúc** | Chốt contract, audit event/episode, sửa thời gian neo index, bổ sung vitals và freshness | Đã phân tích full 5 fold; cải thiện ranking nhỏ, calibration còn yếu; clinical candidates còn mở | Giữ nền TIME+STRUCT để đối chứng M2 |
| **M2 — Model và training nhắm vào tái phát, lịch sử ngắn, đúng horizon** | Training/fusion/pairing và vòng sửa M2R | M2 full: xác suất thô tốt hơn nhưng ranking giảm; M2R đã implement/test/smoke, chưa full | Giữ M1_STRUCT làm nền; chạy CONTROL → EVENT_TIME → RECURRENCE |
| **M3 — Dự báo biến cố mới sau xuất viện bằng landmark/survival** | Tận dụng postdischarge-v3.1, lập baseline PhoBERT cùng cohort, thử head time-to-event | Đã có cohort/config/kết quả HACED nền; phần PhoBERT/survival enhance chưa được xác nhận | Nhánh mở rộng bài toán, quyết định rõ trước khi chạy |
| **M4 — Kiểm chứng, hiệu chuẩn và chốt bản thử nghiệm** | So sánh paired, độ ổn định, calibration, operating point, đóng gói contract inference | Có công cụ phân tích/tuning cũ; chưa đánh giá các model enhance | Protocol áp dụng từ M1; chỉ chốt model sau khi có kết quả |

Luồng mặc định: **M1 → M2 → M4 trên admission**. Nếu chọn mục tiêu ứng dụng sau xuất viện: **tái sử dụng M1/M2 → M3 → M4 trên postdischarge**. Không tự chuyển bài toán đang đánh giá chỉ để có con số tốt hơn.

## 4. M1 — Nền dữ liệu lâm sàng và đầu vào thời gian/cấu trúc

### Câu hỏi và mục tiêu

Model có bị hạn chế vì chưa biết thông tin cũ bao lâu tại thời điểm dự đoán, hoặc chưa được nhìn trực tiếp các biến số sẵn có? Trước khi đánh giá điều đó, nhãn phải phân biệt đúng biến cố và dữ liệu phải có provenance rõ.

### Dữ liệu cần khai thác và kiểm tra

- **Event/episode:** đối chiếu ICD với triệu chứng, imaging và diễn biến tiếng Việt; rà soát nhóm tái khám/chuyển viện/điều trị nối tiếp. Không dùng một khoảng washout cố định để tự động xóa mọi event gần nhau.
- **Phạm vi stroke:** kiểm tra các ca subdural/epidural, trauma, TIA, di chứng và tổn thương cũ. Nhóm “xuất huyết nội sọ không chấn thương” quá rộng để thay thế trực tiếp định nghĩa stroke. Ca có nhiều tổn thương phải đọc bằng chứng, không đổi nhãn chỉ theo một mã.
- **Thời gian:** admission, discharge, index, thời gian từ đợt cấp trước và độ cũ của giá trị đo. Phân biệt timestamp có thật với encounter-time proxy; không gán giờ chính xác cho thông tin chỉ có ngày.
- **Vitals:** SBP/DBP, pulse, BMI và các biến có coverage/quality đủ tốt. Lấy từ key có sẵn trước; text chỉ là nguồn bổ sung khi trích xuất được bằng chứng và kiểm tra đơn vị/giá trị.
- **Labs:** giữ raw value/unit, conversion, nguồn và missing mask. Không nhờ LLM suy đoán số bị thiếu. Nếu không có timestamp đo thì ghi độ chính xác ở mức encounter, không gọi đó là giá trị đo lúc discharge.
- **Bệnh sử/thuốc:** chỉ trích xuất khi note thực sự ghi nhận; giữ phủ định, độ chắc chắn và thời gian. “Không nhắc đến” không tương đương “không mắc/không dùng”. Chưa tạo danh sách thuốc hay compliance giả định.

Nếu dùng LLM để bổ sung semantic extraction, yêu cầu schema có kiểm tra, đoạn nguồn đối chiếu được, cache/version prompt, không suy luận thêm; đầu ra này là dữ liệu trích xuất cần audit, không phải ground truth tự chứng minh. Không đưa triệu chứng/imaging tại admission index vào input của bài toán admission-v3 hiện tại.

### Điều chỉnh code theo khối

| Khu vực code | Việc dự kiến |
|---|---|
| [Admission builder](../tools/build_internal_admission_dataset.py); [postdischarge builder](../tools/build_internal_postdischarge_dataset.py); [repair v3.1](../tools/repair_internal_postdischarge_v3_1.py) | Tái sử dụng parser/cache có sẵn; audit episode, provenance và event-time; version hóa nếu sửa cohort. Không mặc định chạy lại toàn bộ LLM |
| [Dataset/collator/trainer](../src/haced/benchmark.py) | Tách inter-visit gap với age-of-information tại index; bổ sung vitals + mask/freshness, cập nhật tuổi tại index khi có nguồn hợp lệ; giữ padding/visit mask đúng |
| [Model](../src/haced/model.py), [encoders](../src/haced/encoders.py) | Tiếp nhận feature mới qua nhánh thực sự được gọi trong luồng HACED benchmark; không sửa nhầm encoder legacy không dùng |
| [Config admission](../configs/haced_stroke_internal_admission.yaml) | Thêm các experiment/profile trong config chung, không tạo một YAML cho mỗi ablation; ghi feature schema và time-anchor rõ ràng |

Mỗi encounter cần phân biệt ít nhất: khoảng cách tới encounter trước, khoảng cách tới index, thời gian từ discharge gần nhất và cờ thiếu thời gian. Với landmark đúng discharge, gap từ discharge cuối tới index có thể bằng 0 hợp lệ; không ép mọi task phải có gap dương.

Giá trị gần nhất là điểm xuất phát. Delta/trend chỉ tính khi có ít nhất hai quan sát phù hợp và có mask riêng; single-visit không được nhận trend bằng 0 như một quan sát thật.

### Thí nghiệm trong module

Giữ PhoBERT, kiến trúc head và protocol training nền, chạy hai cấu hình tích lũy:

1. **TIME:** sửa/bổ sung thông tin thời gian neo đúng index.
2. **TIME+STRUCT:** trên TIME, thêm vitals và các biểu diễn số/freshness đã audit.

Nếu sửa label/mask/cohort, phải chạy lại **REF** trên cùng cohort đã sửa trước khi so với TIME. Các cấu hình trong module dùng cùng feature availability contract và cùng outer-fold patient mapping.

### Test, đầu ra và điều kiện hoàn tất

- [x] Contract mô tả rõ input được phép tại index, event, timestamp proxy, censoring và horizon masks.
- [ ] Audit nguồn cho event/episode nghi vấn, đặc biệt các trường hợp trước đây nhầm tổn thương cũ/đợt mới; không chỉ đọc các case model sai rồi sửa nhãn theo prediction.
- [x] Đổi index hợp lệ làm đổi temporal features; raw clinical content không tự thay đổi. Không yêu cầu mọi risk đều giảm khi thông tin cũ đi.
- [x] Không có input sau index; không có phenotype/outcome của encounter tương lai hoặc tag suy ra từ nhãn trong predictor.
- [x] Unit/range/missingness, fractional-day gap, tuổi, một visit, padding và lịch sử dài được kiểm thử; thống kê vital mới chỉ học từ train fold.
- [x] Forward/backward và một epoch smoke test không NaN; save/load khôi phục prediction; cấu hình cũ giữ được hành vi cũ khi chưa bật feature mới.
- [ ] Có report REF/TIME/TIME+STRUCT: metric theo horizon, nhóm gap, prior-acute, 1 vs 2+ history, có/không labs.

**Quyết định sau M1:** giữ cải tiến có ích hoặc cần thiết về tính đúng của contract. Nếu time/vitals không tăng metric, không che kết quả: kiểm tra chúng có tín hiệu, coverage và được model sử dụng thật chưa trước khi tăng độ phức tạp.

### Triển khai M1 ngày 16/10/2026: trạng thái và lệnh chạy

**Phạm vi vòng này:** đối chứng engineering trên admission-v3 nguyên trạng. Không rebuild cohort, không đổi label/mask, không gọi LLM, không đổi note sang tiếng Anh, không đổi loss/horizon hay thử M2/M3. Các ứng viên lâm sàng còn mở; không gọi đây là cohort đã được bác sĩ xác minh.

- Đã thêm [clinical feature module](../src/haced/clinical_features.py), hai experiment `m1_time` / `m1_time_struct` trong config admission chung, frozen CV và feature/stat contract trong checkpoint.
- `TIME`: 7 feature/visit về tuổi admission/discharge so với index, độ dài encounter, signed gap với discharge trước, thời gian từ acute encounter lịch sử đã biết và availability flags. Recency và inter-visit interval dùng fractional days; tuổi demographic được cập nhật từ tuổi tại encounter lịch sử và thời gian đã trôi qua, không lấy clinical data của index.
- `TIME+STRUCT`: 91 feature/visit = 7 time + 4 vitals × 6 + 15 labs × 4. Vitals gồm SBP/DBP/pulse/BMI: z-value gần nhất đã biết, observed/available flags, source-discharge-age proxy, delta có mask. Labs giữ kênh value/mask cũ và thêm availability, age proxy, delta/mask. Không có ngày đo thực thì không bịa ngày đo.
- Stats vital fit trên **encounter lịch sử duy nhất trong train fold**, tránh đếm lại cùng encounter do nhiều landmark. Delta chỉ có khi có hai quan sát hợp lệ; missing không thành bình thường. BP đảo thứ tự bị đánh missing, không tự đổi chỗ. Không có learned clipping mới.
- Feature mới đi qua projection residual zero-initialized vào visit states; giữ nguyên HACED acute/chronic và head. Khi tắt M1, không thêm tham số và không đổi RNG/đầu vào legacy. Checkpoint mới yêu cầu đúng feature contract; không dùng checkpoint PhoBERT cũ để infer như thể đã học feature mới.
- [Preflight audit](../results/haced/stroke_internal_admission_v3/m1_preflight/report.md) đã đối chiếu 7.536 encounter với raw, kiểm tra 2.579 mẫu và xác nhận 5 outer-test fold khớp archive PhoBERT. Có 5 candidate phạm vi stroke và 60 cặp acute gần nhau cần đọc lại; không tự coi đó là 65 lỗi nhãn. Danh sách nằm trong artifact riêng `clinical_review_private.json`.
- Đã scan feature trên toàn bộ 2.579 mẫu: finite, padding zero; source/cohort không bị sửa. Đã smoke 1 epoch/fold 1 với PhoBERT thật cho cả hai cấu hình; test runner 5 fold với encoder nhỏ kiểm tra OOF/masks/checkpoint. Metric smoke không dùng kết luận hiệu quả.
- Đã kiểm tra evaluator nạp checkpoint M1 và khôi phục prediction, cùng regression checkpoint PhoBERT cũ trên 516 sample fold 1: max absolute difference = 0. Các test legacy phụ thuộc `src.sequence`/config AMI cũ không có trong repo không được coi là bằng chứng M1 fail hoặc được đánh dấu đã pass.
- Bộ regression liên quan: **54 passed**. Đã kiểm tra resume thực tế (model/optimizer/scheduler được khôi phục, không train thêm khi đã đủ epoch). Chi tiết smoke nằm trong `m1_preflight/smoke_checks.json`.

Preflight đã chạy trên workspace này. Nếu chuyển máy hoặc thay nguồn/cohort, chạy lại trước training; không sửa file folds bằng tay:

```bash
python tools/audit_internal_m1.py
```

Chạy tuần tự hai thí nghiệm đầy đủ (50 epochs tối đa, early stopping, 5 fold như config):

```bash
python run_haced.py --config configs/haced_stroke_internal_admission.yaml --experiment m1_time --cv-profile five_fold
```

```bash
python run_haced.py --config configs/haced_stroke_internal_admission.yaml --experiment m1_time_struct --cv-profile five_fold
```

Hai run nằm dưới `results/haced/stroke_internal_admission_v3/`, tên lần lượt `HACED_Internal_Admission_PhoBERT_M1_TIME_5Fold` và `HACED_Internal_Admission_PhoBERT_M1_TIME_STRUCT_5Fold`. Thư mục có hậu tố `_smoke` chỉ là kiểm tra kỹ thuật, không dùng làm kết quả full. Dừng giữa chừng thì chạy lại cùng lệnh thêm `--resume`; không đổi feature/cohort giữa lần resume.

Baseline cũ được giữ làm REF do cohort/nhãn không đổi và fold đã đối chiếu. Không cần train lại REF chỉ để bật hai thí nghiệm này. Sau khi cả hai có đủ 5 fold, tạo bảng chung và thống kê subgroup:

```bash
python tools/report_internal_m1.py
```

Báo cáo nhanh ghi `m1_comparison/report.md`, `comparison_by_group.csv`, `metrics_by_fold_group.csv`, `confusion_by_group.csv`; kiểm tra paired sample/label/mask/fold, báo mean-fold AP/AUC và pooled confusion ở cutoff 0,5. Chưa có bootstrap CI hay tuning cutoff mới trong tool này. Kết luận mạnh và chọn triển khai vẫn cần protocol M4.

Chạy lại bộ regression liên quan:

```bash
python -m pytest tools/test_haced_m1.py tools/test_haced_vietnamese_notes.py tests/test_internal_admission_v3.py -q
```

## 5. M2 — Model và training nhắm vào nhóm lỗi quan trọng

### 17/10/2026 — Kết luận full M2 và vòng sửa M2R

Đã đọc đủ full 5-fold của STABLE/FUSION/PAIR/SIMPLE, cùng calibration của ba bản chính. Macro AUROC/AP lần lượt: M1_STRUCT **0.6876/0.4801**, STABLE **0.6544/0.4631**, FUSION **0.6453/0.4524**, PAIR **0.6437/0.4416**, SIMPLE **0.6343/0.4425**. Brier thô M2 giảm rõ, nhưng sau cùng calibration, M1_STRUCT vẫn có point estimate tốt hơn: **0.1789** so STABLE **0.1817**, FUSION **0.1835**, PAIR **0.1841**. Không chọn PAIR chỉ vì F1@0.5 cao hơn. Report M2 đang lưu chưa có SIMPLE; đã đọc trực tiếp đủ năm fold của SIMPLE.

Paired patient bootstrap trong từng outer fold, 2.000 lần, model/threshold cố định: M1_STRUCT−REF AP **+0.0035**, 95% CI **[-0.0176,0.0247]**, chưa đủ chắc chắn. PAIR−M1_STRUCT AP **-0.0385**, CI **[-0.0652,-0.0097]**. Đây là conditional/exploratory uncertainty, không gồm retraining seed hay uncertainty của validation fitting.

Behaviour thúc đẩy vòng sửa:

- Cùng top-20% budget 7d (515 cảnh báo), M1_STRUCT bắt **176** positive, PAIR **159**; 30d (420 cảnh báo) **187 vs 162**. Pairing chưa sửa recurrence: prior-acute AP90 **0.5569 → 0.5134**.
- Score 7d/90d gần như một ranking chung (Spearman ~0.999 M1_STRUCT, ~0.986 PAIR). Không mặc định correlation cao là bug vì nhiều event trùng index; cần đánh giá riêng timing.
- Cùng số epoch nhưng accumulation 8 làm giảm optimizer steps/epoch; LR note giảm một nửa và warmup, nên không cô lập được hiệu quả architecture. STABLE/FUSION fold 5 chọn epoch 0 trước khi encoder mở lại.
- Có ca MRI cũ được M2 sửa ranking nhưng ca prior-stroke có event mới vẫn nằm cuối danh sách. NLL guard không phải nguyên nhân duy nhất: FUSION vẫn giảm dù cả năm fold đều chọn epoch AP tốt nhất.

Một diagnostic bổ sung không training: trộn M1_STRUCT và M2_STABLE sau calibration+PAV, một alpha chung chọn trong `{0,0.1,...,1}` bằng validation macro AP mỗi fold (không chọn alpha trên test). Kết quả mean test AUROC/AP **0.6781/0.4719**, kém M1_STRUCT **0.6876/0.4801**. Không đóng gói ensemble này làm ứng viên tốt hơn hoặc tiếp tục tìm alpha bằng test.

#### M2R — Thiết kế đã implement

Giữ **HACED acute/chronic + PhoBERT note Việt + M1 91 feature**, không đổi cohort, index admission, event label hay patient folds. Không rebuild, không gọi LLM, không thêm thông tin từ index encounter vào input; không chuyển task sang postdischarge/M3. Đây là một vòng thử có giả thuyết, chưa bảo đảm tăng metric.

| Experiment | Nội dung | So sánh nhằm trả lời |
|---|---|---|
| `m2r_control` | M1_STRUCT với protocol M1: microbatch 2, accumulation 1, LR note 1e-5, không warmup, pos_weight auto, selection validation AP không NLL guard; thêm lưu RNG/protocol/logits | Đối chứng mới có cùng initialization seed và update budget với hai bản sau |
| `m2r_event_time` | Giữ backbone/fusion gốc; đầu point-mass-at-index + conditional interval hazards, time-query attention theo slot, latest/history delta có mask; cộng likelihood phụ weight 0.2 | Phân biệt event tại index với event muộn và học timing thay vì chỉ một mức risk chung |
| `m2r_recurrence` | EVENT_TIME + auxiliary BCE cân bằng các ô prior-acute × nhãn × horizon, weight 0.2 | Tăng chú ý đến prior-acute positive mà không oversample hoặc ép mọi prior-stroke đều risk cao |

Ba bản có cùng `fold_seed_offset=2000`, max epochs 50/patience 7, optimizer steps/epoch như M1. Tổng số epoch có thể khác do early stopping. CONTROL không phải tái lập đúng seed archive M1 cũ; nó là đối chứng matched cho vòng này. EVENT_TIME là một cơ chế gồm architecture + time-supervision, chưa tách riêng tác dụng từng phần. RECURRENCE chỉ thêm một loss so EVENT_TIME.

**Đầu event-time:** dùng các slot `{0}, (0,7], (7,30], (30,90], ...`. Với `q0=P(event tại index|history)` và `qj=P(event trong bin j | chưa event trước bin, history)`, cumulative risk là `1-(1-q0)*product(1-qj)`. Vì vậy `P7 <= P30 <= P90` theo cấu trúc, không chỉ nhờ penalty. Mỗi slot có query/readout riêng, shared trunk width 64 để hạn chế overfit; thêm ~83k parameter so 136M model. Cơ sở là [discrete-time conditional hazard likelihood / Nnet-survival](https://pmc.ncbi.nlm.nih.gov/articles/PMC6348952/), nhưng point mass tại index và cách dùng mask là adaptation riêng cho cohort này, không nhận là bản sao nguyên paper.

**Thông tin prediction:** chỉ completed historical visits, M1 time features, latest state, earlier-history mean và delta có mask, HACED states. Single-visit có `has_earlier=0`, không dựng thay đổi giả. Query theo slot/recency cho phép ranking khác nhau giữa horizon; không ép correlation giảm như một mục tiêu metric.

**Supervision:** `event.days_to_event` chỉ tạo target/mask cho loss. Đây là timestamp admission có acute stroke theo cohort, không phải thời điểm khởi phát triệu chứng suy diễn. Không phải predictor feature; không thêm label phenotype lâm sàng mới vào JSON. Event đúng ngày 7 thuộc `(0,7]`, ngày 30 thuộc `(7,30]`; sau first event không supervise các conditional bins tiếp theo. Horizon bị mask không tự thành negative; censor giữa bin không nhận nhãn sống hết bin. Kiểm tra event-time không mâu thuẫn labels/masks trước khi training. Không dùng midpoint credit hay bịa thời gian. Ngoài endpoint atom, không mở thêm outcome quan sát ngoài mask canonical. Tính độc lập censoring/đủ ascertainment ngoài bệnh viện chưa được chứng minh; head này không giải quyết observation bias.

**Support thực tế:** 2.579 sample có **423 event tại index; 19 event (0,7]; 47 event (7,30]; 69 event (30,90]**. Train-fold riêng chỉ có 11–16 delayed 0–7d positives. Không hứa tách timing tốt khi tín hiệu quá ít. 180/365d không có support: hazard của slot bị tắt; cột cumulative về sau chỉ carry-forward 90d, **không được sử dụng/diễn giải như dự đoán 180/365d đã học**. Reporting chỉ 7/30/90d.

**Prior/weight fit TRAIN:** bias từng slot từ train risk sets với weak Beta smoothing; support và group weights fit train only. Recurrence weight tính từ counts prior-acute × y trong từng horizon, clipped [0.25,4]; không mining trên validation/test, không nhóm bằng outcome rồi đưa group vào predictor. Loss phụ tập trung vào các ô hiếm; vẫn có nguy cơ calibration/overfit, phải đánh giá sau cùng calibration validation-only.

#### Chạy full M2R

Audit đã chạy trên toàn cohort/frozen folds, không cần chạy lại build data. [Audit](../results/haced/stroke_internal_admission_v3/m2r_preflight/audit.json) có counts/support train từng fold. Muốn tự kiểm tra lại:

```bash
python tools/audit_internal_m2r.py
```

Chạy lần lượt trong môi trường `mimiciv`, không thêm `--max-samples`/`--epochs` vào lệnh full:

```bash
python run_haced.py --config configs/haced_stroke_internal_admission.yaml --experiment m2r_control --cv-profile five_fold
python run_haced.py --config configs/haced_stroke_internal_admission.yaml --experiment m2r_event_time --cv-profile five_fold
python run_haced.py --config configs/haced_stroke_internal_admission.yaml --experiment m2r_recurrence --cv-profile five_fold
```

Nếu dừng giữa chừng, chạy lại đúng lệnh thêm `--resume`, không đổi protocol hoặc chỉ định checkpoint `best` như thể đã có optimizer state. Chạy từng fold riêng được bằng `--start-fold`/`--end-fold`, seed không phụ thuộc đã chạy các fold trước chưa.

Khi đủ năm fold cả ba bản:

```bash
python tools/report_internal_m2r.py
python tools/calibrate_internal_haced.py --experiments m2r_control m2r_event_time m2r_recurrence
```

Output full: `results/haced/stroke_internal_admission_v3/HACED_Internal_Admission_PhoBERT_M2R_*_5Fold/`. Report tại `m2r_comparison/`: paired comparison, metrics/confusion theo prior/history/labs, `event_timing_by_fold.csv`, `event_timing_pooled.csv`, `horizon_rank_correlations.csv`, `confusion_05.png`. Tách day-0/delayed positive, negative nhưng có future event, same top-20% alert budget. Confusion @0.5 không thay thế đánh giá sau validation tuning. Calibration giữ output riêng trong mỗi run, không sửa checkpoint/production.

**Tiêu chí giữ:** EVENT_TIME cần vượt CONTROL về ranking hoặc detection ở cùng budget, nhất là delayed/prior-acute, không chỉ tạo CDF đơn điệu hay giảm correlation. RECURRENCE cần tăng sensitivity/TP ở prior-acute mà không đơn thuần tăng tất cả cảnh báo. So thêm M1_STRUCT+calibration. Nếu không vượt, không promote và không chọn fold/seed/threshold theo test để che kết quả. Đây vẫn là development exploratory trên OOF đã xem.

**Kiểm thử đã thực hiện:** **95 test pass** trong suite M1/M2/M2R/note Việt/builder admission. Có regression legacy/M1/M2; test atom/bin boundaries, censor mask, no post-event supervision, stable CDF/unsupported horizons, no label leakage, shared backbone initialization/RNG, gradients, full five-fold tiny encoder cho cả ba config, strict reload và interrupted resume. Unit fixture tổng hợp chỉ trong RAM xác nhận head có thể học phân biệt early/late; không trộn vào dữ liệu lâm sàng hoặc gọi là bằng chứng performance. Smoke GPU PhoBERT thật: 96 sample/fold1/2 epoch, 34 optimizer steps mỗi epoch, không freeze encoder; auxiliary losses hoạt động, head/M1 projection có cập nhật, cumulative order đúng và reload max difference 0. [Smoke checks](../results/haced/stroke_internal_admission_v3/m2r_preflight/smoke_checks.json). Chưa full training M2R; không dùng smoke metric để tuyên bố model đã tốt hơn.

### Kết luận từ full M1 dẫn tới thiết kế M2

Mean 5-fold, macro trên 7/30/90d, threshold mặc định 0.5:

| Model | AUROC | AUPRC | Brier ↓ | ECE ↓ | F1 |
|---|---:|---:|---:|---:|---:|
| REF PhoBERT | 0.6754 | 0.4766 | 0.2731 | 0.2753 | 0.2993 |
| M1 TIME | 0.6746 | 0.4681 | 0.2674 | 0.2650 | 0.3553 |
| M1 TIME+STRUCT | 0.6876 | 0.4801 | 0.2816 | 0.2798 | 0.2982 |

TIME+STRUCT có tín hiệu ranking nhỏ, nhất là nhóm prior-acute/90d, nhưng chưa có bằng chứng ưu thế bền vững. F1 của TIME tăng không đồng nghĩa ranking tốt hơn. TIME+STRUCT có fold gần như không cảnh báo 30d, fold khác cảnh báo quá nhiều; Brier thua predictor chỉ dùng prevalence train (macro khoảng 0.1894). Vì thế ưu tiên engineering xác suất/training trước khi tăng độ phức tạp. Không dùng F1 đã tune của REF để so với F1 0.5 của M1.

### Triển khai M2: cấu hình và protocol thực thi

Vẫn chỉ dùng [config admission chung](../configs/haced_stroke_internal_admission.yaml), `notes_vi` + PhoBERT, 91 feature M1, cohort/labels/masks và frozen folds không đổi. Không rebuild data, không gọi LLM, không thay API production. Các thử nghiệm là exploratory vì OOF cũ đã được xem để đặt giả thuyết.

| Experiment key | Thay đổi tích lũy | Câu hỏi chính |
|---|---|---|
| `m2_stable` | BCE không class weighting; microbatch 2, accumulation 8; freeze backbone PhoBERT 2 epoch đầu, sau đó mở lại đúng 2 lớp cuối với LR 5e-6; selection AP có NLL guard | Giảm overconfidence/dao động mà vẫn giữ ranking được không? |
| `m2_fusion` | STABLE + LayerNorm hai modality, convex gate theo visit/missingness, dropout toàn text theo bệnh nhân p=0.15, head phụ text/structured weight 0.1 | Text/cấu trúc có bổ sung nhau thay vì một nguồn lấn át không? |
| `m2_pair` | FUSION + matched-history/horizon pair batches, logistic pair loss trên logits weight 0.01 | Phân biệt tái phát với lịch sử tương tự và đặt đúng horizon tốt hơn không? |
| `m2_simple` | Đối chứng tùy chọn: FUSION nhưng tắt acute/chronic decomposition, dùng structured-attention pooling | Hai stream có thêm giá trị so với pooling cùng input/training không? |

STABLE là một gói engineering, không phải ablation tách riêng tác dụng từng hyperparameter. Mọi M2 dùng seed riêng cố định theo fold, giống nhau giữa các ablation và không phụ thuộc việc chạy fold 1 trước hay chạy riêng fold 3. M1 không bị đổi seed hay chạy lại.

**Selection:** chỉ xét validation. AP cao hơn được chọn nếu unweighted macro NLL ≤ 1.05 × NLL của predictor prevalence train đánh giá trên validation. Nếu chưa epoch nào đạt guard, chọn NLL nhỏ nhất và lưu `qualified=false`, không gọi checkpoint đó đạt tiêu chuẩn. NLL dùng raw logits ổn định số học, không dùng tổng loss có auxiliary như NLL. Guard 1.05 là giá trị engineering định trước cho vòng này, không phải ngưỡng an toàn y khoa. Mỗi history ghi NLL, guard, checkpoint update, trạng thái freeze và số optimizer step.

**Accumulation:** BCE được chuẩn hóa theo tổng nhãn quan sát trong mỗi window, kể cả window cuối thiếu microbatch; auxiliary/monotonic dùng cùng observation weighting. Accumulation không tạo thêm ranking pair giữa hai forward riêng. Với pair batch size 2, mỗi cặp vẫn nằm cùng một forward. Số lần xuất hiện từng sample vẫn là một mỗi epoch, không oversampling âm thầm đổi prevalence.

**Pairing:** 4 context từ history trước index: có/không acute stroke đã biết × 1/2+ encounter. Ghép khác bệnh nhân, cùng context, nhãn đối lập và mask quan sát ở horizon tương ứng. Ngày 22 được phép negative 7d/positive 30d. Context/patient ID/label chỉ dùng sampler/loss, không đưa vào predictor. Đây là matched-history pairing, không khẳng định mọi cặp đều được bác sĩ xác nhận là “hard”. Log số cặp theo horizon và số batch có pair loss hoạt động. Không tự coi bệnh sử giống nhau là mọi yếu tố lâm sàng đã matched.

**Fusion:** khi note không có, gate text bằng 0; structured không bao giờ bị modality dropout. Auxiliary text không nhận supervision từ sample thật sự thiếu text hoặc bị drop. Nhánh dual-stream vẫn giữ HACED; tên gate/attention không là bằng chứng nhân quả. SIMPLE vẫn có structured encoder/time attention và PhoBERT, không phải baseline tuyến tính hay text-only.

**Checkpoint/resume:** lưu contract M1, training protocol M2, optimizer/scheduler, selector và RNG. `--resume` cần checkpoint `last`, giữ nguyên protocol (kể cả số epoch); thay cấu hình thì phải dùng run mới. Không tiếp tục từ `best` như thể đã khôi phục đầy đủ training state. Nếu run đã early-stop thì resume không huấn luyện thêm âm thầm.

Chạy lần lượt ba thí nghiệm chính; không thêm `--max-samples` hoặc `--epochs` vào lệnh full:

```bash
python run_haced.py --config configs/haced_stroke_internal_admission.yaml --experiment m2_stable --cv-profile five_fold
python run_haced.py --config configs/haced_stroke_internal_admission.yaml --experiment m2_fusion --cv-profile five_fold
python run_haced.py --config configs/haced_stroke_internal_admission.yaml --experiment m2_pair --cv-profile five_fold
```

Đối chứng bổ sung và báo cáo sau khi chạy đủ fold:

```bash
python run_haced.py --config configs/haced_stroke_internal_admission.yaml --experiment m2_simple --cv-profile five_fold
python tools/report_internal_m2.py --include-simple
```

Nếu chỉ chạy ba bản chính: `python tools/report_internal_m2.py`. Report kiểm tra paired idx/sample/patient/fold/label/mask; xuất đủ metrics từng fold/horizon/group, confusion matrix dạng đếm tại 0.5, so REF và M1_STRUCT. Không tự lấy threshold trên test. File `_smoke` không được dùng như kết quả full.

### Calibration diagnostic: tách lỗi xác suất khỏi lỗi xếp hạng

[Tool calibration](../tools/calibrate_internal_haced.py) export **raw logits thật** từ checkpoint; không đảo sigmoid từ xác suất đã làm tròn/bão hòa. Platt slope dương có regularization fit riêng trên validation mỗi fold, đánh giá outer test. Có các đối chứng RAW@0.5, PLATT@0.5, PLATT+PAV@0.5, RAW+validation-F1 và PLATT+PAV+validation-F1. PAV là projection ba horizon có support 7/30/90d, không dùng label; nó có thể thay ranking và được báo riêng. Calibration từng head đơn điệu không tạo thêm tri thức phân biệt case.

```bash
python tools/calibrate_internal_haced.py --experiments scratch_phobert m1_time m1_time_struct
python tools/calibrate_internal_haced.py --experiments m2_stable m2_fusion m2_pair
```

Lệnh đầu được chạy trong vòng triển khai này; lệnh sau chỉ chạy khi M2 full hoàn tất. Mỗi run có `calibration_diagnostic/`: export validation/test tách biệt, hash checkpoint/cohort + config, calibrator/threshold từng fold, prediction, metrics và report. Cache export dùng lại khi provenance khớp. Kết quả gốc/checkpoint gốc không bị ghi đè. Validation nhỏ nên calibration/threshold có thể dao động; đây không phải operating point được duyệt lâm sàng.

**Kết quả đã chạy đủ 5 fold**, macro 7/30/90d; calibration fit chỉ validation, test export kiểm tra khớp prediction gốc:

| Model | Brier gốc → Platt | ECE gốc → Platt | F1 gốc @0.5 → Platt @0.5 | F1 khi tune RAW trên validation |
|---|---:|---:|---:|---:|
| REF | 0.2731 → 0.1798 | 0.2753 → 0.0598 | 0.2993 → 0.3042 | 0.4864 |
| M1 TIME | 0.2674 → 0.1793 | 0.2650 → 0.0636 | 0.3553 → 0.2662 | 0.4840 |
| M1 TIME+STRUCT | 0.2816 → 0.1789 | 0.2798 → 0.0625 | 0.2982 → 0.3141 | 0.5040 |

AUROC hầu như giữ nguyên; chênh AP rất nhỏ có thể đến từ tie/độ chính xác số sigmoid, không phải học thêm tín hiệu (tool lưu cả ranking từ logits để đối chiếu). PAV có tác động rất nhỏ trong vòng này. Calibration cải thiện rõ xác suất nhưng không sửa discrimination/ca tái phát khó; F1 @0.5 không nhất thiết tăng (TIME giảm). F1 tune RAW và Platt+PAV gần như bằng nhau: thay cutoff không tạo tri thức mới. Đây là bằng chứng để tách mục tiêu M2: giữ calibration như lớp xử lý có provenance, còn cải thiện ranking phải đến từ biểu diễn/training. So sánh này chưa có patient-bootstrap CI hoặc kiểm chứng prospective.

Xem [REF calibration](../results/haced/stroke_internal_admission_v3/HACED_Internal_Admission_PhoBERT_Scratch_5Fold/calibration_diagnostic/report.md), [TIME calibration](../results/haced/stroke_internal_admission_v3/HACED_Internal_Admission_PhoBERT_M1_TIME_5Fold/calibration_diagnostic/report.md), [STRUCT calibration](../results/haced/stroke_internal_admission_v3/HACED_Internal_Admission_PhoBERT_M1_TIME_STRUCT_5Fold/calibration_diagnostic/report.md). Mỗi thư mục có `calibration.png` so Brier/ECE theo horizon, mean và sample-SD giữa fold.

**Kiểm thử:** suite liên quan M1/M2/note Việt/builder admission: 69 test pass. Bốn cấu hình M2 chạy đủ 5 fold bằng encoder tiny trong test; có test label/mask/tag không đổi prediction, window cuối accumulation, negative 7d/positive 30d, missing note/dropout/gradient, exact interrupted resume và từ chối đổi protocol. Smoke GPU dùng PhoBERT thật: STABLE/FUSION/PAIR, 96 sample/fold 1/3 epoch; freeze hai epoch đầu rồi mở encoder, reload max difference = 0, pair loss hoạt động 20/19/20 batch ở ba epoch. [Smoke checks](../results/haced/stroke_internal_admission_v3/m2_preflight/smoke_checks.json). Warnings trong tiny smoke là strata hiếm và PyTorch nested-tensor; không coi smoke metric là chất lượng full. Chưa chạy full training M2.

Preflight pairing trên toàn training partition của 5 frozen fold, epoch 0: **388/395/391/392/395 cặp hợp lệ**, cả ba horizon đều có pair, không trùng sample trong epoch và số batch không tăng so với random batch size 2. Đây là kiểm tra sampler, không phải kết quả training. [Pair coverage](../results/haced/stroke_internal_admission_v3/m2_preflight/pair_coverage.json).

### 21/10/2026 — M2H: readout đóng băng và kiểm tra regularization mạnh hơn

M2H đã chạy đủ 5 fold trên representation của M1 TIME+STRUCT: giữ nguyên backbone,
fit scaler/head chỉ trên train, chọn một C chung cho 7/30/90d theo validation macro
AP. Macro AUROC/AP **0.6922/0.4977**, so với M1 **0.6876/0.4801**; F1 sau cùng
calibration/validation-F1 gần như không đổi: **0.5054 vs 0.5040**. Mức tăng AP tập
trung ở đầu bảng xếp hạng và không đồng đều giữa fold. Nhóm prior-stroke + nhiều
history + có labs vẫn yếu ở 7d (AUROC khoảng 0.52, 26 positive); chưa giải quyết
được chỉ bằng thay head. Không thay checkpoint của API.

**Bước tiếp theo duy nhất trong vòng này:** mở grid về C nhỏ hơn (L2 mạnh hơn),
vì 3/5 fold đã chọn C thấp nhất của grid cũ. Giữ các C cũ để validation có thể
giữ lại head cũ; không bắt buộc mọi fold phải chọn regularization mạnh hơn.
Grid mới: `1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1`. Không đổi input, cohort,
mask, fold, loss của readout, class weighting hoặc sampler.

```bash
python tools/run_internal_head_regularization.py --config configs/haced_stroke_internal_admission.yaml
```

Cấu hình ở `head_probe_regularization` trong YAML admission chung. Tool đọc cache
full M2H cũ **read-only**, kiểm tra checksum/provenance/split và replay cả M1 lẫn
head M2H cũ; thiếu/stale cache thì dừng, không fallback chạy encoder/GPU. Không
nhân đôi representation cache. Nếu bị ngắt, chạy lại đúng lệnh; không cần
`--resume`. Thay config/code thì dùng output directory mới để tránh trộn run.

Kết quả mới nằm tại
`results/haced/stroke_internal_admission_v3/HACED_Internal_Admission_PhoBERT_M2H_StrongReg_5Fold/`.
Report so sánh `SOURCE_M1`, `ORIGINAL_PROBE` (M2H đã chạy) và `LINEAR_PROBE` (grid
mới): ranking/F1/calibration, nhóm yếu, cùng top-5/10/20% budget và confusion.
`partition_diagnostics.csv` tách train/val/test để kiểm tra generalization gap;
`regularization_selection_by_fold.csv` ghi C được chọn và có chạm biên grid
không. Chọn C, calibration và threshold không sử dụng test. Test đã được xem
qua nhiều vòng phát triển nên kết quả vẫn là exploratory, không là external
validation độc lập hoặc cơ chế tự động chọn bản production.

**Trạng thái:** đã test và smoke cả 5 fold trên cache thật với GPU bị ẩn, không
train full. Thư mục `_smoke` không có `final_summary.json` và không dùng kết
luận hiệu quả. Suite liên quan **84 passed**; hash của toàn bộ 134 file trong
run M2H cũ không đổi sau smoke. Đây là trạng thái tại 21/10; kết quả full và bước
tiếp theo được cập nhật bên dưới.

### 22/10/2026 — Kết luận StrongReg và M2A: fine-tune evidence có kiểm soát

StrongReg đã chạy full 5 fold: macro AUROC/AP **0.6899/0.4881**, F1 sau
calibration/validation-F1 **0.5108**. So M2H cũ **0.6922/0.4977/0.5054**, ranking
không tốt hơn dù xác suất thô bớt lỗi. Fold 5 tăng AP validation chỉ **0.00035**
nhưng AP test giảm **0.05654**; validation nhỏ làm lựa chọn C nhạy. Nhóm
prior-stroke + nhiều history + có labs vẫn yếu. Không tiếp tục mở grid C và
không tự thay model trong API.

**M2A là một thí nghiệm tiếp theo, không phải kết quả đã cải thiện:** khởi tạo
đúng M1 TIME+STRUCT từng fold và head tuyến tính **M2H cũ**, không lấy StrongReg.
Giữ nguyên cohort, stats, ICD, labels/masks, note Việt, horizon và frozen fold.
Không gọi LLM, tạo feature, thêm sample hoặc dùng thông tin tại admission index.

- Đóng băng PhoBERT, structured/note fusion encoders, M1 projection, chronic
  GRU, gate, target/horizon embeddings; các module này luôn ở eval mode.
- Chỉ cập nhật `chronic_attn`, `residual_proj`, `acute_attn`, `acute_decay` và
  head tuyến tính: **137.478 tham số**. HACED vẫn có acute/chronic evidence.
- TRAIN masked BCE cân bằng trọng số giữa các horizon theo xác suất quan sát
  trên train (không phải class/group weighting), cộng L2 neo về trọng số khởi
  tạo M1/M2H. Không dùng legacy auxiliary losses trong vòng fine-tune này.
- LR evidence `5e-6`, head `1e-5`, tối đa 15 epochs, accumulation 4 microbatch,
  patience 4. Checkpoint epoch 0 luôn là ứng viên; chỉ thay best khi validation
  macro AP tăng **hơn 0.005** so best hiện có. Đây là heuristic bảo thủ, không
  phải bảo đảm thống kê hoặc bảo đảm test không giảm.
- Cache mới nằm **trước evidence**: không thể dùng representation sau head của
  M2H để cập nhật evidence. Encoder chạy một lần/fold; các epoch học trên
  context đóng băng. Giữ nguyên độ rộng padding/source microbatch vì time
  features legacy phụ thuộc V; shuffle các microbatch nguyên khối, không đổi
  ngầm baseline bằng cách re-pad bệnh nhân.
- Chỉ validation chọn epoch/calibration/threshold. Test chỉ đánh giá sau khi
  nạp lại best. Lưu prediction validation từng epoch để phân tích độ nhạy lựa
  chọn sau này; không dùng test để lựa chọn C/epoch hay chỉnh lại nhãn.

```bash
python tools/run_internal_evidence_adaptation.py --config configs/haced_stroke_internal_admission.yaml
```

Nếu bị ngắt, chạy lại có `--resume`:

```bash
python tools/run_internal_evidence_adaptation.py --config configs/haced_stroke_internal_admission.yaml --resume
```

Cấu hình trong `evidence_adaptation` của YAML admission chung. Kết quả:
`results/haced/stroke_internal_admission_v3/HACED_Internal_Admission_PhoBERT_M2A_EvidenceAdapt_5Fold/`.
`run.log` theo dõi encode/epoch; `report.html` tự so sánh M1/M2H/M2A, subgroup,
fixed-budget và confusion. `results/history_fold_<f>.csv`,
`results/validation_trajectory_fold_<f>.npz` và `completion_fold_<f>.json` ghi
epoch/best và fallback. Nếu `best_epoch=0`, fine-tune đã chạy nhưng chưa đạt
điều kiện thay checkpoint ban đầu; không được gọi đó là gain.

Checkpoint `models/fold_<f>/{best,last}.pth` chỉ lưu phần thích nghi + optimizer,
RNG và provenance, không nhân đôi PhoBERT. Đây là schema M2A: loader nằm trong
tool mới và cần checkpoint M1/head M2H nguồn; không nạp thẳng file delta vào
evaluator/API legacy. Resume kiểm tra config/code/source/context hashes;
không đổi protocol giữa chừng. Các kết quả M1/M2H/StrongReg cũ không bị ghi đè.

**Trạng thái triển khai trước full:** đã implement, test và smoke trên GPU cả 5 checkpoint thật.
Bộ regression khi triển khai có **94 passed**; có kiểm tra gradient,
frozen mode/weights, mask, padding, epoch-zero fallback, save/load, exact resume
và runner/report 5 fold bằng fixture. Smoke thật cập nhật cả evidence lẫn head;
metric smoke không dùng kết luận hiệu quả. Chờ full rồi phân tích ranking,
nhóm prior-stroke và trade-off tại cùng budget, không chọn chỉ vì F1 tăng.

**Kết quả full đã nhận ngày 22/10:** macro AUROC/AP **0.6918/0.4970**, F1 sau
calibration/validation-F1 **0.5050**, chưa tăng có ý nghĩa so M2H cũ
**0.6922/0.4977/0.5054**. Bốn fold chọn epoch 0; chỉ fold 5 chọn epoch 3,
validation AP tăng nhưng test AP giảm khoảng 0.00354. Ở các operating point
đang so sánh, không cứu FN cũ ở cả ba horizon; chưa khắc phục nhóm prior-acute
+ nhiều history + labs. Không mặc định quy lỗi cho PhoBERT: ViHealthBERT từng
không tốt hơn, và một score không thể phát hiện chắc chắn dấu hiệu mới chưa có
trong input. Giữ M2H làm reference, chuyển sang kiểm tra thông tin lâm sàng có
nguồn trước index mà representation/readout cũ có thể chưa khai thác tốt.

### 22/10/2026 — Clinical hybrid: clinical timeline + residual trên M2H

**Giả thuyết:** phân biệt bệnh sử, trạng thái khám được ghi nhận và thay đổi
giữa encounter có thể giúp nhóm prior-stroke mà attention fine-tune chưa cứu
được. Không coi nhóm này có cơ chế sinh học đã xác nhận hoặc hứa AUROC 0.8.

#### Hai setup và một đối chứng chung

| Setup/model | Phần neural/readout | Phần clinical |
|---|---|---|
| `warm_start`: `M2H_BASE` → `HYBRID` | Tái sử dụng đúng M1 TIME+STRUCT + M2H cũ, read-only | Học residual mới trên logit nền |
| `scratch`: `M2H_BASE` → `HYBRID` | Train HACED mới, sau đó fit readout M2H **mới**, không nạp checkpoint supervised cũ | Học residual mới từ đầu |
| `CLINICAL_ONLY` (tự chạy trong mỗi setup) | Không nhận score/representation neural | Cùng clinical timeline, cùng tree search; baseline là class prior fit train |

`scratch` vẫn khởi tạo text encoder từ **general-language pretrained PhoBERT**
như các thí nghiệm scratch trước; không phải random-init toàn bộ mô hình ngôn
ngữ. Đây là pipeline **huấn luyện theo giai đoạn**, không joint-backprop cây qua
PhoBERT. Nhánh clinical không thay đổi representation neural trong vòng này.
Scratch base giữ architecture/loss/budget của M1 nhưng đặt seed tường minh
`42 + fold_id`; vì có biến động retraining/seed, chênh warm vs scratch không
được gọi là tác động nhân quả riêng của warm-start. So sánh `M2H_BASE` với
`HYBRID` trong từng run mới cô lập giá trị bổ sung của residual.

#### Feature và provenance

[Extractor](../src/haced/clinical_timeline.py) tạo **61 biến**, không phải 61
phép đo mới: 7 bối cảnh/time/demo + 12 biến số × (giá trị gần nhất, age proxy,
delta có thật) + 9 khẳng định lâm sàng × (trạng thái, age proxy).

- Bốn vitals: SBP/DBP/pulse/BMI; sáu labs: glucose/HbA1c/creatinine/LDL/INR/platelets.
  Đọc từ giá trị canonical đã có, không chạy lại lab regex/normalization.
- NIHSS/GCS chỉ nhận số nguyên hợp lệ trong `fullExam`/`partExam` của note Việt:
  NIHSS 0–42, GCS 3–15. Không đọc score từ phần tiền sử, radiology hoặc note index.
  Range/diễn biến mơ hồ, denominator sai, score mâu thuẫn trong encounter → missing.
- Khẳng định có nguồn: hypertension/diabetes/AF/heart failure/stroke sequelae;
  motor deficit/aphasia/dysarthria/exam stable tách riêng, chỉ dùng phần khám
  cho nhóm trạng thái thần kinh. Không đồng nhất liệt với thất ngôn.
- Negated = −1, affirmed = +1, unknown/conflict/uncertain = NaN. Không nhắc đến
  không có nghĩa không mắc. XGBoost xử lý missing trực tiếp; không tạo giá trị bình thường.
- Last/delta dùng các quan sát hợp lệ theo encounter. Một history không có trend.
  Discharge là **availability proxy**, không khẳng định measurement lúc xuất viện.
  Nội dung mơ hồ mới không được bị một giá trị cũ carry-forward che lấp.
- Chỉ đọc `input_visits`, index clock và identity/guard; không đọc index/future
  clinical content, event/label reason, English notes hoặc hard-negative outcomes.
- Không gọi LLM trong vòng này. Đây là **rule-grounded extraction**, chưa phải
  concepts đã được bác sĩ xác minh. Không trích xuất thuốc/compliance hoặc tự suy
  onset/thời điểm đo. Không sửa cohort, nhãn event hay masks.

Artifact chung là
`results/haced/stroke_internal_admission_v3/clinical_timeline_v1/`, **không phải
cohort khác**. Có `feature_coverage.csv`, `extraction_quality.json`, manifest +
hashes và `extraction_evidence_private.jsonl` quyền **0600**, chứa đoạn nguồn,
section, offsets và trạng thái chấp nhận/loại. Không đưa clinical quotes vào
HTML/log. Cache stale/corrupt phải dừng, không âm thầm dùng lại.

#### Objective, selection và kiểm chứng

`z_new,h = z_M2H,h + lambda * r_h(clinical_timeline)`. XGBoost dùng logit nền
làm training `base_margin`, masked log-loss fit TRAIN only. Cây chỉ nhìn 61
clinical features, không nhìn nhãn nhóm FN/FP, lý do event hay toàn bộ embedding
hàng nghìn chiều. Không oversampling hoặc ép mọi prior-stroke phải có score cao.

Chọn **chung** depth/L2/round/lambda trên validation macro AP 7/30/90d:
depth [2,3], L2 [10,50], learning rate 0.03, tối đa 150 rounds, kiểm tra mỗi
10 rounds, lambda [0,0.25,0.5,1]. Muốn thay baseline phải tăng validation AP
ít nhất 0.002; đây là guard heuristic, không bảo đảm test gain. `lambda=0`
giữ **đúng nguyên logit M2H**, không đổi intercept/temperature ngầm.
Clinical-only dùng class priors fit train, không mượn score M2H.

Giữ patient folds/masks/units cũ; test không chọn cấu hình. Calibration + F1
threshold fit validation như các run trước; raw ranking lưu riêng. Report có
subgroups, confusion, same global budget 5/10/20%, paired FN→TP/TP→FN,
selection/fallback từng fold và feature gain (không phải causal XAI).

Runner lưu model JSON, schemas/hashes, head nguồn/scratch head và completion
receipt từng fold. Chạy lại cùng lệnh tự bỏ qua fold hoàn tất **sau khi kiểm
checksum**; fold dở chạy lại, không resume giữa một tree grid. Source/config/code
thay đổi thì dừng, dùng output mới để không trộn các run.

#### Lệnh chạy full

Môi trường hiện tại đã có XGBoost; dependency cũng nằm trong `requirements.txt`.
Trên máy mới:

```bash
python -m pip install -r requirements.txt
```

**1. Warm-start hybrid + clinical-only** (không train lại PhoBERT):

```bash
python tools/run_internal_clinical_hybrid.py --config configs/haced_stroke_internal_admission.yaml --setup warm_start
```

**2. Scratch hybrid, giai đoạn neural — phải chạy xong trước bước 3:**

```bash
python run_haced.py --config configs/haced_stroke_internal_admission.yaml --experiment clinical_hybrid_scratch_base --cv-profile five_fold
```

Nếu bị ngắt khi train neural, chạy lại lệnh bước 2 thêm `--resume`.

**3. Scratch hybrid, giai đoạn readout mới + clinical-only + residual:**

```bash
python tools/run_internal_clinical_hybrid.py --config configs/haced_stroke_internal_admission.yaml --setup scratch
```

Hai report full nằm ở:

- `HACED_Internal_Admission_PhoBERT_ClinicalHybrid_WarmStart_5Fold/report.html`
- `HACED_Internal_Admission_PhoBERT_ClinicalHybrid_Scratch_5Fold/report.html`

dưới `results/haced/stroke_internal_admission_v3/`. Theo dõi `run.log` và
`status.json`: full chỉ hoàn tất khi `complete_5fold: true`, `smoke: false`.
Đọc thêm `comparison_macro.csv`, `subgroup_summary.csv`, `budget_summary.csv`,
`selection_by_fold.csv`, `paired_errors_by_fold.csv`, `confusion_tuned.png`.
`final_summary.json` là raw hybrid; metrics calibrated/tuned ở comparison files.
Không nạp tree delta trực tiếp vào evaluator/API legacy: hybrid cần source
HACED checkpoint + readout + clinical schema + trees + calibrator đúng fold.

**Test/smoke triển khai:** regression cuối **159 passed** (135 warning hiện
có của tiny CV/nested tensors, không có test fail); full CLI 5-fold warm/scratch bằng fixture,
checksums/resume và test-label invariance. Smoke warm thực tế đủ 5 fold trên
128 mẫu/partition; đã train scratch PhoBERT thật 1 epoch trên 96 mẫu/fold 1,
strict replay/reload source rồi fit readout mới và clinical hybrid. Đã kiểm
7.138 source spans khớp exact text gốc và replay quyết định baseline M2H trên
toàn bộ validation/test của 5 fold. Chưa chạy
training full, metric smoke không chứng minh performance. Bộ test:

```bash
python -m pytest tools/test_internal_clinical_hybrid.py tools/test_internal_head_probe.py tools/test_internal_head_regularization.py tools/test_internal_evidence_adaptation.py tools/test_haced_m1.py tools/test_haced_m2.py tools/test_haced_m2r.py tools/test_haced_vietnamese_notes.py -q
```

Receipt kỹ thuật: `clinical_timeline_v1/preflight_smoke_checks.json` và
`clinical_timeline_v1/preflight_tests.xml` dưới result root admission.

### Câu hỏi và mục tiêu

Model có thể phân biệt nguy cơ nền với thay đổi gần đây, giảm phụ thuộc mẫu văn bản và phân biệt tốt hơn ca tái phát với tái khám ổn định không? Kiến trúc hai nhánh có tạo giá trị vượt một mô hình đơn giản dùng cùng thông tin không?

### Thiết kế và dữ liệu cần khai thác

- **Nhánh nền/chronic:** bệnh nền, tiền sử/di chứng, gánh nặng bệnh kéo dài; không mặc định tiền sử đột quỵ làm giảm nguy cơ.
- **Nhánh gần đây/acute:** trạng thái gần nhất và thay đổi so với nền, kèm thời gian đến index. “Gần đây” chỉ là dữ liệu biết trước index, không phải triệu chứng mới chưa xuất hiện trong input.
- **Lịch sử ngắn:** có đường dự đoán từ trạng thái đơn encounter; thiếu delta phải được biểu diễn là thiếu, không dựng diễn tiến giả.
- **Text có cấu trúc:** giữ section bệnh sử/diễn biến/khám/radiology và encounter-time; kiểm tra đoạn copy/lặp. Không xóa kết quả MRI cũ chỉ vì nó chứa từ “cấp”, mà gắn đúng ngữ cảnh thời gian.
- **Fusion có regularization:** thử nhánh text và structured riêng với fusion học được; head phụ hoặc modality dropout là ứng viên để kiểm tra, không ép trọng số các modality bằng nhau.
- **Tokenization:** audit thuật ngữ/viết tắt và word segmentation PhoBERT; so sánh preprocessing tương thích pretraining nếu cần. Không coi vài token `<unk>` là nguyên nhân đã chứng minh của toàn bộ lỗi.

LLM extraction, nếu dùng, phải có cùng quy tắc nguồn/missing/negation như M1. Không thay toàn bộ note gốc bằng summary LLM vì có thể mất thông tin hoặc sinh thêm diễn giải.

### Training hướng vào lỗi tái phát và sai horizon

Tạo cặp **hard positive lẫn hard negative** trong cùng kiểu bệnh sử: có tiền sử stroke nhưng có biến cố mới so với có tiền sử stroke nhưng không ghi nhận biến cố trong horizon đủ quan sát. Có thể ghép gần về tuổi, burden, độ dài lịch sử và gap, nhưng không tạo quá nhiều model riêng cho những subgroup nhỏ.

Negative phải được xác định **theo horizon và mask**. Ví dụ event ngày 22 là negative 7 ngày nhưng positive 30 ngày; không buộc mọi hard negative phải âm ở toàn bộ horizon.

Sampler và ranking loss chỉ dùng nhãn train fold; tag phụ thuộc outcome không được trở thành predictor input. Giữ/ghi nhận số lần mỗi mẫu được dùng để tránh việc oversampling âm thầm đổi prevalence huấn luyện. Đo số cặp hợp lệ và loss/gradient thực sự hoạt động: gradient accumulation không tự tạo cặp giữa những forward pass riêng.

### Điều chỉnh code theo khối

| Khu vực code | Việc dự kiến |
|---|---|
| [Model](../src/haced/model.py), [encoders](../src/haced/encoders.py), [benchmark](../src/haced/benchmark.py) | Fusion nền–diễn biến, single-visit fallback, section/missing handling, head phụ/regularization nếu được chọn |
| [Sampler](../src/haced/sampling.py) và loss ranking trong model | Cặp theo horizon/context; log coverage và contribution của loss; không chỉ bật sampler cũ rồi coi bài toán ghép cặp đã được giải quyết |
| [Config admission](../configs/haced_stroke_internal_admission.yaml) | Nhóm cấu hình đề xuất FULL, PAIR và SIMPLE trong cùng config; ngân sách tuning tương đương |
| [Phân tích behaviour](../tools/analyze_phobert_internal.py) | So sánh trước/sau trên cùng sample, subgroup, case suite và ablation; không hard-code schema mới theo cách làm hỏng report cũ |

### Thí nghiệm trong module

| ID kế hoạch | Nội dung | So sánh chính |
|---|---|---|
| FULL | Fusion/biểu diễn nền–diễn biến mới trên đầu vào tốt nhất của M1 | Với đầu vào M1, training protocol nền |
| PAIR | FULL + training hard positive/negative theo horizon và bệnh sử | Với FULL để tách tác dụng training |
| SIMPLE | PhoBERT + gộp lịch sử đơn giản + cùng thông tin thời gian/structured | Với FULL/PAIR để kiểm tra giá trị tăng thêm của kiến trúc |

Các ID kế hoạch FULL/PAIR/SIMPLE nay tương ứng `m2_fusion`/`m2_pair`/`m2_simple`, có thêm đối chứng `m2_stable` như mô tả trên. Chưa cần thử đồng thời mọi biến thể gate, attention, dropout, contrastive và backbone.

### Test, đầu ra và điều kiện hoàn tất

- [ ] Bỏ/đổi label, label mask hoặc hard-negative supervision không làm đổi forward prediction ở chế độ eval khi input lâm sàng giữ nguyên.
- [ ] Các cặp có đủ horizon mask; test ca negative 7d/positive 30d; không sử dụng patient test để mining/pretraining hoặc chọn cặp.
- [ ] Text-only, structured-only, missing modality và single-visit chạy được; không có nhánh mới chỉ tồn tại nhưng không nhận gradient.
- [ ] Trained ablation so sánh giá trị kiến trúc; inference-only zero stream chỉ dùng giải thích checkpoint.
- [ ] Có confusion matrix và recall/FPR theo nhóm; cải thiện prior-acute không chỉ đến từ tăng mọi cảnh báo trong nhóm.
- [ ] FULL/PAIR được so với SIMPLE cùng input, split, note preprocessing và ngân sách tuning; nếu SIMPLE tương đương/tốt hơn thì ưu tiên mô hình đơn giản hơn.

**Quyết định sau M2:** chỉ giữ cơ chế có bằng chứng tăng ranking/giá trị cảnh báo hoặc độ ổn định. Tên “acute/chronic” và hình attention không tự chứng minh model đã học đúng cơ chế lâm sàng.

## 6. M3 — Dự báo biến cố mới sau xuất viện bằng landmark/survival

### Vai trò và trạng thái

Đây là nhánh thay đổi mục tiêu sang dự báo tương lai sau discharge, không phải ablation trên admission. Repo **đã có** `data/internal_stroke_postdischarge_v3_1`, [config](../configs/haced_stroke_internal_postdischarge_v3_1.yaml), repair/audit và kết quả HACED nền. Tái sử dụng những phần này trước, không build thêm cohort trùng mục tiêu.

Theo manifest hiện có:

| Horizon | Mẫu quan sát được | Dương | Âm | Prevalence |
|---|---:|---:|---:|---:|
| 7 ngày | 4.689 | 53 | 4.636 | 1,13% |
| 30 ngày | 3.581 | 177 | 3.404 | 4,94% |
| 90 ngày | 1.509 | 367 | 1.142 | 24,32% |

Không dùng các con số khảo sát discharge sơ bộ trước audit làm thống kê cuối của v3.1. Số mẫu dương không đồng nghĩa số bệnh nhân hoặc biến cố độc lập; cần kiểm đếm riêng trước khi chọn độ phức tạp model và stratification.

### Việc cần làm thành một module

1. **Đánh giá lại contract ứng dụng:** tại discharge, dùng history hợp lệ cùng encounter vừa hoàn tất; outcome là đợt mới sau discharge, không phải continuation. Tái sử dụng `outcome_review.json`, kiểm tra ngày onset/recognition và admission proxy, không giả định mọi chronology đã chính xác hoàn toàn.
2. **Lập baseline PhoBERT trên cùng postdischarge-v3.1:** config hiện có dùng Clinical-Longformer; cần cấu hình note tiếng Việt gốc/PhoBERT rõ ràng trước khi đo giá trị survival. Không lấy PhoBERT admission làm baseline định lượng thay thế.
3. **Thử discrete-time survival head:** dùng phần follow-up quan sát được và event/censoring likelihood; suy ra cumulative risk đơn điệu. Bắt đầu với ít khoảng thời gian có support, không tách nhiều subtype/head trên 53 mẫu dương 7 ngày.
4. **So sánh với BCE trên cùng landmark cohort:** cùng encoder/input/fold/budget; ưu tiên 30 ngày cho quyết định ban đầu, vẫn báo cáo 7 và 90 ngày. Đây là đề xuất cần chốt cho experiment mới, không phải tuyên bố config hiện tại đã chọn 30 ngày làm primary.

### Các ràng buộc quan trọng

- Survival không tự sửa outcome bỏ sót ở bệnh viện khác, observation bias hoặc follow-up không đầy đủ. Outcome trước mắt là stroke mới được ghi nhận trong hệ thống dữ liệu.
- Lần encounter cuối không tự trở thành negative đầy đủ. Thời gian theo dõi bằng 0 không tạo thêm thông tin survival; không hứa số mẫu hữu ích chắc chắn tăng.
- v3.1 có thể có mask không đơn điệu do bất định ở đúng cutoff. Không chuyển các mask này thành censoring time một cách máy móc; cần reconstruct event-time interval/censoring contract hoặc likelihood phù hợp. Không coi `mask=0` luôn đồng nghĩa mất theo dõi.
- Ngày onset chỉ có độ chính xác theo ngày phải được xử lý như interval ở boundary; không mặc định 00:00 là giờ khởi phát chính xác.
- Khi landmark là discharge cuối, recency bằng 0 của encounter mới hoàn tất là đúng; vẫn cần thời gian của các encounter trước, thời gian từ đợt bệnh cũ và freshness của measurement.
- Các cột `interval_hazard` hiện có trong output HACED không chứng minh đã có survival model: luồng BCE hiện trả placeholder zero; cần implement và test loss/head thực sự.
- Nếu biết tử vong trong nguồn dữ liệu, phải chốt cách xử lý; không mặc định mọi bệnh nhân còn sống hoặc tự coi tử vong là âm tính stroke.

### Code, test và điều kiện hoàn tất

Chủ yếu tác động builder/repair khi contract cần sửa, dataset/collator, head/loss trong `src/haced/model.py`, đánh giá trong `src/haced/multihorizon.py` và config postdischarge-v3.1. Config admission không bị đổi mục tiêu theo.

- [ ] Số patient/event độc lập và support từng outer/validation fold được báo cáo; không tuyên bố 5 fold ổn chỉ vì tổng số sample đủ.
- [ ] Baseline PhoBERT–BCE trên cùng cohort có kết quả trước khi kết luận survival tốt hơn.
- [ ] Test bằng ví dụ tổng hợp: event trước/sau cutoff, onset interval, censoring giữa các bin, không follow-up, biến cố trước discharge và continuation.
- [ ] Cumulative risk không giảm theo horizon; likelihood không dùng thông tin sau censoring; mask bất định không bị diễn giải thành negative.
- [ ] Báo cáo ranking/calibration theo horizon cùng giả định censoring và số mẫu đóng góp; metric có trọng số censoring phải mô tả cách ước lượng trọng số và tránh vùng gần như không còn support.

**Quyết định sau M3:** chọn BCE hay survival theo kết quả trên cùng bài toán; không bắt buộc giữ survival nếu dữ liệu/thời điểm sự kiện chưa đủ tin cậy. Không so AP 0,403 của admission với AP của postdischarge để kết luận model tiến/lùi.

## 7. M4 — Kiểm chứng, hiệu chuẩn và chốt bản thử nghiệm

### Code/công cụ cần tái sử dụng hoặc mở rộng

| Khu vực code | Phần việc |
|---|---|
| [CV](../src/haced/cv.py), [runner](../run_haced.py), [benchmark](../src/haced/benchmark.py) | Lưu/tái sử dụng patient-fold mapping, resolved config và feature contract; ngân sách training/selection có thể đối chiếu |
| [Metrics](../src/haced/metrics.py), [multi-horizon](../src/haced/multihorizon.py) | Đánh giá theo mask, cách tổng hợp fold/OOF, metric mới cho survival nếu có; giữ rõ metric ranking, probability và cutoff |
| [Checkpoint evaluator](../tools/evaluate_multihorizon_checkpoint.py), [F1 tuning](../tools/tune_haced_f1_thresholds.py) | Export validation/test không lẫn, thêm calibration có provenance và dùng đúng checkpoint/schema; không tuning trên test |
| [Behaviour report](../tools/analyze_phobert_internal.py) | Báo cáo paired, CI theo patient, subgroup, confusion matrix và case explanations trên feature/model version mới |
| [Inference](../stroke_inference/README.md) | Chỉ kiểm tra/cập nhật sau khi chọn ứng viên; không tự deploy model enhance từ một trial chưa đánh giá |

### Protocol dùng xuyên suốt, không đợi chạy hết mới áp dụng

| Trục đánh giá | Báo cáo bắt buộc | Ý nghĩa quyết định |
|---|---|---|
| Xếp hạng | AP/AUPRC và AUROC từng horizon, mean/std fold; CI paired theo bệnh nhân | Model có phân biệt tốt hơn trên cùng bài toán không? |
| Giá trị ưu tiên | Recall và PPV trong top 10%/20% score; recall ở FPR 5%/10%/20% | Lợi ích khi giới hạn số người được cảnh báo/ưu tiên |
| Quyết định phân loại | Confusion matrix, precision, recall, specificity, FPR, F1, tỷ lệ cảnh báo | Đánh đổi vận hành tại cutoff đã chốt |
| Xác suất | Calibration plot, Brier, ECE và so với predictor prevalence phù hợp | Score có gần xác suất thực tế trong cohort đánh giá không? |
| Nhóm khó | Prior-acute vs không ghi nhận, 1 vs 2+ visits, gap, missing labs/vitals | Có giảm lỗi đã nhắm tới hay chỉ tăng metric trung bình? |
| Độ ổn định | Paired comparison trên cùng patient/fold; nhiều seed cho ứng viên cuối | Mức cải thiện có đáng tin thay vì phụ thuộc lần chạy? |
| Behaviour/XAI | Case suite TP/TN/FP/FN, đổi gap, bỏ section/modality, trained ablation | Cơ chế mới có hành vi phù hợp với giả thuyết không? |

Các subtype outcome chỉ phân tích sensitivity trên ca dương nếu không xây dựng được tập negative và câu hỏi so sánh hợp lệ. Subgroup nhỏ phải báo n/event và CI, không chọn kiến trúc chỉ theo dao động trong nhóm quá nhỏ.

### Chống leakage và so sánh công bằng

- Cố định **outer patient mapping** trong mỗi cohort; chỉ cùng random seed chưa đủ nếu stratification/cohort đã thay đổi. Lưu fold membership thực tế và checksum dataset/config/code.
- Normalization, preprocessing học từ dữ liệu, hard-pair mining, supervised tuning và calibration chỉ fit trong training/validation phù hợp. Nếu domain-adaptive pretraining trên note nội bộ, không dùng note outer-test patient cho thí nghiệm được gọi là inductive.
- Validation dùng chọn checkpoint/hyperparameter; outer test dùng báo cáo. Khi tuning nhiều cấu hình, giữ ngân sách tương đương và log mọi trial, không chỉ trial tốt nhất.
- Cutoff F1/FPR vận hành phải fit từ validation hoặc inner cross-fit. `Recall@FPR` suy từ ROC test có thể dùng như mô tả ranking, không được trình bày như cutoff đã chọn trước để deploy.
- Không pool score khác thang giữa các fold rồi gọi đó là mean-fold AUROC/AP. Báo riêng metric gộp OOF và trung bình fold; bootstrap giữ các sample cùng patient đi cùng nhau.
- Baselines/thang điểm so trên cùng eligibility/label mask; thang điểm gốc không phải xác suất 7/30/90 ngày. Nếu so F1 sau tuning, comparator cũng phải được tuning bằng validation, không chỉ tuning HACED.
- Nhiều landmark của một patient hoặc cùng event không phải quan sát độc lập. Báo số event/patient độc lập; phân tích độ nhạy với trọng số theo patient nếu mục tiêu sử dụng yêu cầu.
- Test/OOF hiện tại đã được xem để sinh giả thuyết. Những cải tiến tiếp theo là **kết quả phát triển mang tính exploratory**, không gọi đó là một external/prospective test hoàn toàn chưa từng được sử dụng. Re-split lại dữ liệu đã xem không tạo ra dữ liệu mới chưa từng được thấy.

### Chọn model và cutoff

Với admission enhance, báo cáo tất cả horizon và ưu tiên phân tích 7/30 ngày cùng nhóm tái phát. Trước vòng tuning mới, ghi rõ tiêu chí validation chính; có thể giữ macro AP 7/30/90 như baseline để đối chiếu, nhưng không âm thầm đổi tiêu chí sau khi thấy test. Với postdischarge, đề xuất chọn AP 30 ngày làm tiêu chí chính sau khi xác nhận support.

Không đặt một mức AUROC hoặc mức tăng tối thiểu tùy ý rồi coi đó là chuẩn y tế. Một ứng viên đáng giữ khi cải thiện có tính ổn định, hoặc bắt được nhiều ca hơn ở cùng mức cảnh báo/FPR, mà không gây suy giảm đáng kể ở nhóm quan trọng. CI còn rộng thì kết luận “chưa rõ”, không ép thành thắng/thua.

Sau khi chọn ứng viên về ranking, thử calibration đơn giản có regularization, ví dụ logistic recalibration với slope dương. Fit trong validation/inner cross-fit và kiểm tra trên outer test; không fit lại trên toàn OOF rồi báo metric trên chính OOF đó. Calibration đơn điệu giữ ranking trong từng fold nhưng không sửa ca bị xếp hạng sai. Nếu calibration riêng từng horizon làm risk mất đơn điệu, cần xử lý và đánh giá nhất quán toàn pipeline.

Giữ cutoff 0,5 và cutoff F1-validation như hai mốc nghiên cứu. Chỉ chốt operating point mới theo mục đích/capacity khi có yêu cầu sử dụng cụ thể; chưa có cơ sở gọi một mức recall/FPR bất kỳ là ngưỡng an toàn lâm sàng.

### Đầu ra và điều kiện hoàn tất

- [ ] Một bảng so sánh chung theo cohort/horizon, có CI paired, confusion matrix và cảnh báo về cách tổng hợp.
- [ ] Ứng viên cuối được kiểm tra thêm các seed đã định trước, ví dụ 3 seed; không chọn seed tốt nhất để báo cáo.
- [ ] Report tập trung vào nhóm/case nào được sửa, nhóm/case nào tệ đi; XAI là giải thích computation, không khẳng định quan hệ nhân quả sinh học.
- [ ] Nếu có model được chọn: lưu checkpoint, model/input-schema version, vocab, train-fold stats, note segmenter/tokenizer, time-anchor, horizon definitions, calibration và threshold provenance.
- [ ] Lưu đầy đủ checkpoint/fold của thí nghiệm 5-fold. Chọn một fold hoặc ensemble không mặc nhiên có metric bằng mean CV; phương án refit/ensemble cuối phải được định nghĩa, kiểm tra và có calibration tương ứng trước khi đưa vào API.
- [ ] Test parity offline ↔ inference trên cùng input, missing modalities, serialization và error handling trước khi đổi `stroke_inference/`; đây là công việc handoff sau khi model được chọn, không thực hiện trong lần viết tài liệu này.

## 8. Danh mục chạy dự kiến và cách cập nhật trạng thái

Các tên dưới đây là ID theo dõi; các experiment M1/M2 nằm chung config admission. M3 là kế hoạch độc lập. Không sinh thêm YAML cho từng thay đổi nhỏ.

| ID | Module | So sánh nhằm trả lời | Trạng thái hiện tại |
|---|---|---|---|
| REF | M1 | Tái lập baseline hoặc train lại trên cùng cohort đã sửa nếu nhãn thay đổi | Giữ baseline cũ; đã kiểm tra khớp prediction fold 1 và outer folds 1–5; không đổi cohort |
| TIME | M1 | Lợi ích của thời gian neo index | Đã phân tích full; ranking không tăng |
| TIME+STRUCT | M1 | Lợi ích tăng thêm của vitals/structured freshness | Đã phân tích full; ranking tăng nhỏ, chưa bền vững |
| STABLE | M2 | Ổn định training/xác suất | Full đã phân tích; raw calibration tốt hơn nhưng ranking giảm |
| FULL | M2 | Lợi ích fusion nền–diễn biến | Full đã phân tích; chưa giữ fusion mới |
| PAIR | M2 | Lợi ích hard positive/negative theo context/horizon | Full đã phân tích; chưa giữ pairing mới |
| SIMPLE | M2 | Kiến trúc mới có cần thiết so với baseline đơn giản cùng input? | Full đã phân tích; chưa có calibration, ranking không thắng |
| CONTROL/EVENT_TIME/RECURRENCE | M2R | Training matched + timing head + recurrence objective | Implement/test/smoke; chờ ba run full |
| PD-PHOBERT-BCE | M3 | Baseline tiếng Việt trên postdischarge-v3.1 | Chưa xác nhận có kết quả trong snapshot này |
| PD-PHOBERT-SURV | M3 | Lợi ích survival so với BCE cùng cohort | Chưa implement/đánh giá theo lộ trình |

Không chạy toàn bộ grid ngay từ đầu. Hoàn tất test và đọc kết quả M1 trước; chỉ mở M2 sau khi contract ổn định. M3 có baseline/giả thuyết riêng. M4 được dùng để đánh giá từng vòng, không phải thêm một loạt model mới.

Mỗi lần hoàn tất một experiment/module, cập nhật ngay tại tài liệu này:

| Ngày | Module/ID | Dataset + fold mapping | Code/config/checkpoint | Kết quả chính và nhóm lỗi | Quyết định tiếp theo |
|---|---|---|---|---|---|
| 16/10/2026 | Khởi tạo lộ trình | Admission-v3; ghi nhận postdischarge-v3.1 có sẵn | Chỉ thêm tài liệu | Chưa có kết quả enhance mới | Bắt đầu M1 khi có yêu cầu implement |
| 16/10/2026 | M1 — TIME/TIME+STRUCT | Admission-v3 không đổi; frozen CV khớp archive | Code/config + audit + regression + smoke GPU | Chưa có metric full; clinical candidates chưa adjudicate | Chạy hai lệnh full rồi so bằng report M1; chưa đánh dấu M1 hoàn tất |
| 16/10/2026 | M1 — đọc kết quả full | Cùng admission-v3/frozen folds | REF/TIME/TIME_STRUCT và report M1 | STRUCT AUC/AP 0.6876/0.4801; ranking tăng nhỏ, calibration và prior-acute vẫn yếu | Giữ nền M1_STRUCT, mở M2; chưa tự đổi nhãn clinical candidates |
| 16/10/2026 | M2 + calibration diagnostic | Cohort/nhãn không đổi | STABLE/FUSION/PAIR/SIMPLE, checkpoint protocol và tools report/calibration | Test/smoke engineering; chưa full training | Chạy ba bản M2 chính, so ranking/calibration/recurrence cùng capacity trước khi chọn |
| 17/10/2026 | M2 — phân tích full | Cùng admission/frozen folds | 4 run full + calibration | Raw probability tốt hơn nhưng ranking và prior-acute không tăng; M1_STRUCT vẫn là candidate | Không promote M2; mở vòng sửa M2R |
| 17/10/2026 | M2R — implement/test/smoke | Cohort/nhãn/folds không đổi | Atom+hazard head, train-only priors/recurrence weights; audit/report | Chưa metric full; tests và GPU smoke không là bằng chứng hiệu quả | Chạy CONTROL → EVENT_TIME → RECURRENCE, cùng report/calibration |

Trạng thái nên dùng: `Đề xuất` → `Đang implement` → `Đã qua test/smoke` → `Đang chạy full` → `Đã phân tích` → `Giữ / Không giữ / Chưa đủ bằng chứng`. Chỉ đánh dấu hoàn tất khi có artifact và kết luận, không đánh dấu hoàn tất chỉ vì đã viết code.

## 9. Các hướng chưa ưu tiên và cơ sở tham khảo

Chưa ưu tiên đổi encoder lớn hơn, nối nhiều vòng fine-tune từ dataset tiếng Anh, tạo dữ liệu lâm sàng synthetic bằng LLM, hoặc tăng rất nhiều nhánh/subtype head. Chúng chưa trực tiếp giải quyết các điểm mù đã được kiểm chứng, có thể làm tăng chi phí/overfit và khó tách nguyên nhân cải thiện.

Sau M1/M2, nếu text vẫn là điểm nghẽn, mới cân nhắc domain-adaptive pretraining trên note Việt có sẵn, giới hạn train patient của từng fold; hoặc thêm nguồn ngoài có contract phù hợp. Việc đổi backbone không thay thế được xử lý thời gian, event và observation process.

Các nguồn phương pháp dùng để định hướng, không phải bằng chứng chúng chắc chắn cải thiện dataset này:

- [AHA/ASA — Updated Definition of Stroke](https://stacks.cdc.gov/view/cdc/156323/cdc_156323_DS1.pdf): ranh giới stroke với subdural/epidural và tổn thương khác; liên quan M1.
- [GRU-D, Che và cộng sự](https://www.nature.com/articles/s41598-018-24271-9): biểu diễn missingness và thời gian; liên quan M1/M2.
- [PhoBERT — hướng dẫn chính thức](https://github.com/VinAIResearch/PhoBERT): tương thích word segmentation với pretraining; liên quan M2.
- [Dynamic Prediction by Landmarking](https://onlinelibrary.wiley.com/doi/10.1111/j.1467-9469.2006.00529.x): định nghĩa landmark và cập nhật dự báo; liên quan M3.
- [Nnet-survival, Gensheimer và Narasimhan](https://pubmed.ncbi.nlm.nih.gov/30701130/): neural discrete-time survival; liên quan M3.
- [On Calibration of Modern Neural Networks, Guo và cộng sự](https://proceedings.mlr.press/v70/guo17a.html): tách calibration khỏi discrimination; liên quan M4.
