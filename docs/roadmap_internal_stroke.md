# Lộ trình enhance AI dự đoán stroke từ lịch sử encounter Bạch Mai

Cập nhật: **16/10/2026**. Đây là tài liệu kế hoạch và theo dõi trạng thái, không phải xác nhận các cải tiến đã được implement hoặc đạt hiệu quả.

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

“Đã có artifact/kết quả” không có nghĩa mọi giả thuyết lâm sàng đã được xác minh. Lần cập nhật tài liệu này chỉ kiểm tra trạng thái file/code, không chạy lại training hay chứng nhận lại toàn bộ chất lượng cohort.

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
| **M1 — Nền dữ liệu lâm sàng và đầu vào thời gian/cấu trúc** | Chốt contract, audit event/episode, sửa thời gian neo index, bổ sung vitals và freshness | Đã có chẩn đoán; các thay đổi enhance chưa được triển khai/đánh giá trong lộ trình này | Làm trước |
| **M2 — Model và training nhắm vào tái phát, lịch sử ngắn, đúng horizon** | Fusion nền–diễn biến, sử dụng note có ngữ cảnh, hard positive/negative theo horizon, đối chứng đơn giản | Đề xuất; chưa có kết quả cho thiết kế mới | Sau khi M1 có contract và test ổn định |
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

- [ ] Contract mô tả rõ input được phép tại index, event, timestamp proxy, censoring và horizon masks.
- [ ] Audit nguồn cho event/episode nghi vấn, đặc biệt các trường hợp trước đây nhầm tổn thương cũ/đợt mới; không chỉ đọc các case model sai rồi sửa nhãn theo prediction.
- [ ] Đổi index hợp lệ làm đổi temporal features; raw clinical content không tự thay đổi. Không yêu cầu mọi risk đều giảm khi thông tin cũ đi.
- [ ] Không có input sau index; không có phenotype/outcome của encounter tương lai hoặc tag suy ra từ nhãn trong predictor.
- [ ] Unit/range/missingness, fractional-day gap, tuổi, một visit, padding và lịch sử dài được kiểm thử; mean/std/clip parameters học từ train fold.
- [ ] Forward/backward và một epoch smoke test không NaN; save/load khôi phục prediction; cấu hình cũ giữ được hành vi cũ khi chưa bật feature mới.
- [ ] Có report REF/TIME/TIME+STRUCT: metric theo horizon, nhóm gap, prior-acute, 1 vs 2+ history, có/không labs.

**Quyết định sau M1:** giữ cải tiến có ích hoặc cần thiết về tính đúng của contract. Nếu time/vitals không tăng metric, không che kết quả: kiểm tra chúng có tín hiệu, coverage và được model sử dụng thật chưa trước khi tăng độ phức tạp.

## 5. M2 — Model và training nhắm vào nhóm lỗi quan trọng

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

Các ID trên là tên kế hoạch, **chưa phải experiment key có thể chạy**. Chưa cần thử đồng thời mọi biến thể gate, attention, dropout, contrastive và backbone. Chỉ mở thêm ablation khi FULL/PAIR cho thấy một giả thuyết đáng kiểm tra.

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

Các tên dưới đây là **ID kế hoạch**, không phải tên folder/config đã được tạo. Mỗi task chỉ có một config chung với các experiment override; không sinh thêm YAML cho từng thay đổi nhỏ.

| ID | Module | So sánh nhằm trả lời | Trạng thái hiện tại |
|---|---|---|---|
| REF | M1 | Tái lập baseline hoặc train lại trên cùng cohort đã sửa nếu nhãn thay đổi | Baseline admission cũ có kết quả; REF cho cohort sửa chưa chạy |
| TIME | M1 | Lợi ích của thời gian neo index | Chưa chạy |
| TIME+STRUCT | M1 | Lợi ích tăng thêm của vitals/structured freshness | Chưa chạy |
| FULL | M2 | Lợi ích fusion nền–diễn biến | Chưa chạy |
| PAIR | M2 | Lợi ích hard positive/negative theo context/horizon | Chưa chạy |
| SIMPLE | M2 | Kiến trúc mới có cần thiết so với baseline đơn giản cùng input? | Chưa chạy |
| PD-PHOBERT-BCE | M3 | Baseline tiếng Việt trên postdischarge-v3.1 | Chưa xác nhận có kết quả trong snapshot này |
| PD-PHOBERT-SURV | M3 | Lợi ích survival so với BCE cùng cohort | Chưa implement/đánh giá theo lộ trình |

Không chạy toàn bộ grid ngay từ đầu. Hoàn tất test và đọc kết quả M1 trước; chỉ mở M2 sau khi contract ổn định. M3 có baseline/giả thuyết riêng. M4 được dùng để đánh giá từng vòng, không phải thêm một loạt model mới.

Mỗi lần hoàn tất một experiment/module, cập nhật ngay tại tài liệu này:

| Ngày | Module/ID | Dataset + fold mapping | Code/config/checkpoint | Kết quả chính và nhóm lỗi | Quyết định tiếp theo |
|---|---|---|---|---|---|
| 16/10/2026 | Khởi tạo lộ trình | Admission-v3; ghi nhận postdischarge-v3.1 có sẵn | Chỉ thêm tài liệu | Chưa có kết quả enhance mới | Bắt đầu M1 khi có yêu cầu implement |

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
