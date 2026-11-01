# Đánh giá lại HACED từ bài toán, dữ liệu và kết quả thực nghiệm

Ngày đánh giá: 29/10/2026. Phạm vi chính là cohort MIMIC v2.1 và các run đã tạo ra kết quả HACED; đối chiếu thêm implementation hiện tại. Mục đích là xác định điều gì đáng tiếp tục nghiên cứu, không phải xây dựng lập luận rebuttal.

## Kết luận nghiên cứu

**HACED có tín hiệu dự báo trong cohort hiện tại, nhưng bằng chứng chưa xác lập được rằng mô hình học một phân tách acute–chronic có ý nghĩa lâm sàng, hoặc rằng decomposition và gate đáng với độ phức tạp tăng thêm.** Kết quả stroke tốt hơn một số baseline là bằng chứng về checkpoint dự báo trên nhãn đang dùng; từ đó suy ra cơ chế acute–chronic đã được xác nhận là một bước suy luận quá xa.

Vấn đề cần giải quyết trước tiên nằm ở định nghĩa kết cục và quy trình quan sát. Trong test, **97–98% nhãn dương ở 7 ngày được gán thời điểm bằng index admission**. Nhãn đến từ mã ICD của đợt nằm viện, không có thời điểm khởi phát tương ứng. Do đó, thí nghiệm hiện tại pha trộn dự báo tình trạng được ghi nhận trong đợt nhập viện hiện tại với dự báo một đợt có mã bệnh trong tương lai. Nó chưa phải phép kiểm chứng rõ ràng cho giả thuyết “acute evidence dự báo biến cố mới sắp xảy ra”.

Các kết quả bổ sung làm suy yếu thêm lập luận về cơ chế: Shared cao hơn full HACED trên AMI/AKI; acute-output-only cao hơn full trên stroke; một logistic probe 15 đặc trưng lịch sử vượt full trên AMI. Chênh lệch full–Shared có khoảng bootstrap chứa 0 trên cả ba bệnh. Đồng thời, một số bảng trong PDF không tái lập được từ artifact hiện có và ngân sách huấn luyện thực tế giữa các run không đồng đều.

Điều này **chưa chứng minh mọi ý tưởng trong HACED đều sai**. Nó cho thấy cần quay lại một bài toán quan sát được, một baseline đơn giản được tối ưu nghiêm túc và một giả thuyết cơ chế có thể bị bác bỏ. Không có lý do khoa học buộc phương pháp tiếp theo phải giữ đầy đủ các thành phần hoặc giữ tên HACED.

## 1. Phạm vi và mức độ chắc chắn

Đã kiểm kê **60 run hoàn tất** trong các thư mục `sequence_{stroke,ami,aki}_v2_1_*`, gồm existing methods, CARER, additional baselines, HACED ranking và ba HACED survival run của stroke. Có 59 run với prediction CSV; riêng AMI ODE-GAT chỉ còn test-metric artifact, nên số của run đó chưa được tái tính độc lập. Đã tính lại metric của 59 run và đối chiếu sample IDs, labels, masks. Các metric AP/AUC/Recall@FPR10 tính lại khớp summary được lưu trong các run.

Đã tái dựng cohort từ `admissions`, `patients`, `diagnoses_icd` gốc của MIMIC-IV 3.1, rồi đối chiếu **toàn bộ nhãn và mask test** của ba checkpoint HACED. Các kiểm tra kiến trúc dùng code và trọng số checkpoint, không cần chạy Longformer hay huấn luyện lại HACED. Một logistic probe nhỏ được fit mới trên train để kiểm tra mức độ khó của bài toán.

| Loại kết luận | Ví dụ | Giới hạn |
|---|---|---|
| Xác nhận trực tiếp | Nhãn/mask tái lập; metric; code không dùng causal mask; gate có đường bypass | Đúng với code/artifact đã kiểm tra |
| Kiểm tra tính toán | Thay visit sau làm đổi state visit trước; note projection tạo offset khi không có note | Chẩn đoán phép tính, không phải hiệu ứng lâm sàng |
| Phân tích thăm dò | Logistic probe, subgroup, patient bootstrap | Test đã được xem qua nhiều lần; không phải nghiên cứu xác nhận mới |
| Giả thuyết cần thử | Batch nhỏ, clipping và mất cân bằng làm tối ưu hóa kém | Chưa có gradient trace hoặc multi-seed experiment để xác nhận nguyên nhân |
| Chưa biết | Prior được chốt trước hay sau khi xem validation/test; run nào là nguồn của các ô PDF bị lệch | Không suy diễn động cơ hoặc tự tạo provenance |

Code lịch sử được lấy từ revision `main` ghi trong [config_provenance.json](../../results/haced_research_audit_20261029/config_provenance.json); đây không phải snapshot CLI/config bất biến của từng run. Inventory và epoch logs có thể phản ánh những lần chạy bị ngắt hoặc override không còn được ghi đầy đủ. Những hạn chế này được giữ nguyên trong cách diễn giải.

Các nguồn chính: [inventory 60 run](../../results/haced_research_audit_20261029/all_runs.csv), [metric tính lại](../../results/haced_research_audit_20261029/metrics_recomputed.csv), [source snapshot](../../results/haced_research_audit_20261029/source_snapshot), [SHA-256 provenance](../../results/haced_research_audit_20261029/provenance_sha256.csv).

## 2. Bài toán hiện tại thực sự đo điều gì?

### 2.1. Index admission không phải thời điểm khởi phát

Builder lấy index là thời điểm nhập viện. Đầu vào gồm các đợt nằm viện đã hoàn tất trước index. “Event” là lần nhập viện có mã target đầu tiên tại hoặc sau index; nếu chính đợt index có mã target thì `days_to_event = 0`. Mã bệnh có thể ở bất kỳ vị trí chẩn đoán được sử dụng, không đồng nghĩa biến cố được xác nhận mới xuất hiện đúng lúc nhập viện.

Tài liệu chính thức của MIMIC mô tả `diagnoses_icd` là các chẩn đoán phục vụ thanh toán cho đợt nằm viện, được mã hóa khi xuất viện; bảng không có cột onset. Gán `admittime` cho những mã đó là lựa chọn của pipeline, không phải thời điểm biến cố do dữ liệu cung cấp. [MIMIC diagnoses_icd](https://mimic.mit.edu/docs/iv/modules/hosp/diagnoses_icd.html).

| Test, horizon 7 ngày | Dương quan sát | Dương có timestamp tại index | Tỷ lệ | Dương có timestamp sau index |
|---|---:|---:|---:|---:|
| Stroke | 1,206 | 1,172 | 97.18% | 34 |
| AMI | 1,703 | 1,670 | 98.06% | 33 |
| AKI | 10,053 | 9,835 | 97.83% | 218 |

Không được diễn giải bảng này thành “97–98% biến cố lâm sàng đã xảy ra lúc index”: bệnh có thể có từ trước hoặc phát triển trong đợt nằm viện. Kết luận được phép là **timestamp nhãn không phân biệt được những khả năng đó**.

![Tỷ lệ nhãn dương được gán timestamp tại index](../../results/haced_research_audit_20261029/figures/index_admission_positive_share.png)

Ở 365 ngày, tỷ lệ này vẫn là 57.85%/56.00%/59.40% cho stroke/AMI/AKI. Nhiều dự báo tại các index khác nhau trỏ đến cùng một đợt có mã bệnh: 2,026 stroke-positive index samples ở 365 ngày tương ứng 1,172 target admissions; 16,556 AKI-positive samples tương ứng 9,835 admissions. Đánh giá theo sample dự báo là hợp lệ nếu đó là đơn vị sử dụng đã chọn, nhưng các con số này không phải số biến cố mới độc lập. Xem [event reuse](../../results/haced_research_audit_20261029/event_reuse.csv).

Phép kiểm tra bỏ day-0, giữ nguyên checkpoint, cho thấy tập dương thực sự sau index ở horizon ngắn rất nhỏ:

| HACED, 7 ngày | AP toàn tập quan sát | AP sau khi bỏ day-0 | Prevalence sau khi bỏ day-0 | Dương còn lại |
|---|---:|---:|---:|---:|
| Stroke | 0.11443 | 0.00334 | 0.000690 | 34 |
| AMI | 0.13291 | 0.00189 | 0.000676 | 33 |
| AKI | 0.46772 | 0.01388 | 0.005229 | 218 |

AP phụ thuộc prevalence nên không được coi mức giảm AP là phép đo trực tiếp sự suy giảm năng lực trên cùng một bài toán. Đây là **một estimand khác và một kiểm tra về thành phần nhãn**. Không retrain, không có CI cho subgroup rất ít positive, và việc loại day-0 bằng thông tin kết cục chỉ phù hợp cho phân tích hồi cứu này; một risk set triển khai phải xác định được bằng thông tin có tại landmark.

### 2.2. “Acute” đang được suy từ lịch sử có thể rất cũ

Khoảng cách từ lần xuất viện lịch sử gần nhất đến index có trung vị **85.07 ngày** trên toàn cohort, và khoảng **70 ngày** trong tập test quan sát ở horizon 7 ngày; p90 gần 900 ngày trong tập sau. Khoảng 31% raw samples chỉ có một historical visit.

Trong nhánh legacy, `dt_reverse` lấy lần nhập viện lịch sử cuối làm mốc 0. Nó phản ánh khoảng cách **giữa các đợt lịch sử**, không trực tiếp phản ánh độ cũ của lịch sử so với thời điểm cần dự báo. Hai bệnh nhân có chuỗi lịch sử giống nhau nhưng quay lại sau 1 ngày và sau 2 năm có thể nhận cùng tensor recency. Age legacy cũng lấy từ visit lịch sử cuối.

Vì thế, một stream ưu tiên “visit mới nhất” trong chuỗi chưa phải stream nhận ra tình trạng cấp tại index. Đặc biệt, lab summary của một đợt nằm viện cũ không giữ đủ diễn tiến nội viện để xác định một thay đổi cấp ở hiện tại. Sửa timestamp đầu vào là cần thiết, nhưng không tự tạo ra quan sát sinh lý mới mà dữ liệu không có.

Implementation hiện tại có nhánh M1 opt-in sửa recency về index và cập nhật age; nhánh legacy vẫn giữ hành vi cũ để tương thích checkpoint. Chọn `visit_time_key: discharge_time` riêng lẻ chỉ đổi timestamp của visits; nó không tự bật nhánh recency-to-index. Xem [benchmark.py](../../src/haced/benchmark.py), phần tạo `dt_reverse` và nhánh `m1_features`.

### 2.3. First future code chưa phải first incident disease

Pipeline không loại hết người có target disease trong lịch sử, không tách rõ first recorded event với recurrent event, và không có cơ chế xác nhận hai đợt mã hóa liên tiếp là hai biến cố lâm sàng độc lập. Có prior target trong retained history là 25.5%/38.6%/60.6% các positive samples 7 ngày tương ứng stroke/AMI/AKI. Có thể học được cả khả năng tái nhập viện, persistence và lặp mã hóa.

Code scope cũng cần được bác sĩ rà lại. Trên các admissions gốc có target code:

- Có 1,342/14,827 stroke-coded admissions chỉ thuộc nhóm I62/432 so với một định nghĩa hẹp loại toàn bộ nhóm này. Các nhóm đó có cả mã subdural/epidural. Định nghĩa AHA/ASA loại subdural/epidural khỏi stroke, nhưng **không được suy ra toàn bộ 1,342 ca đều sai**: đây là số cần phân loại lại ở cấp mã/ca. [AHA/ASA scientific statement](https://pmc.ncbi.nlm.nih.gov/articles/PMC11078537/).
- Có 1,009/16,537 AMI-coded admissions chỉ dựa vào ICD-9 410 có ký tự thứ năm `2` khi so với bộ mã loại subsequent-episode-of-care. Đây là cảnh báo về khả năng lặp chăm sóc, chưa phải kiểm chứng từng ca không có MI mới.
- AKI dùng diagnosis code 584/N17, chưa phải onset từ chuỗi creatinine/urine output. Không được suy ý nghĩa early AKI detection chỉ từ nhãn này.

Nguồn: [target-code scope](../../results/haced_research_audit_20261029/target_code_scope.json). Các tỷ lệ ở đoạn này thuộc raw admission table, không phải prevalence test.

### 2.4. Follow-up không đồng nghĩa theo dõi không có biến cố

Follow-up lấy mốc muộn nhất từ các admissions/discharges, thông tin tử vong nội viện và `dod`. Một lần quay lại bệnh viện ở ngày 400 không chứng minh bệnh nhân không có stroke ở bệnh viện khác trong 365 ngày trước đó. MIMIC có liên kết tử vong ngoài viện đến một năm sau xuất viện; điều này không cung cấp một năm theo dõi đầy đủ cho stroke, AMI hoặc AKI không tử vong. [MIMIC patients](https://mimic.mit.edu/docs/iv/modules/hosp/patients.html).

Ở test 7 ngày, lần lượt 1,882/1,870/1,547 negative samples stroke/AMI/AKI được coi là quan sát đủ nhờ mốc tử vong muộn hơn last contact. Điều này minh họa việc thông tin sống/chết đang được dùng thay cho quan sát endpoint khác. Death chưa được mô hình hóa rõ như competing event; bệnh nhân tử vong sớm có thể lại bị mask ở các horizon sau.

Có thể chọn nghiên cứu **target-coded hospitalization được ghi nhận tại bệnh viện này**. Khi đó cần nói rõ đây là kết cục phụ thuộc hệ thống ghi nhận và sử dụng dịch vụ, định nghĩa administrative observation window tương ứng, và không gọi trực tiếp là absolute clinical disease risk. Nếu mục tiêu là biến cố lâm sàng bất kể nơi xảy ra, cần thêm nguồn xác minh/capture; đổi kiến trúc không thể phục hồi những biến cố không được quan sát.

### 2.5. Masking đơn thuần chưa xử lý đúng censoring

Ngay cả khi censoring độc lập, lấy các mẫu biết nhãn rồi fit BCE không trọng số vẫn có thể làm lệch xác suất. Ví dụ toán học độc lập với MIMIC: chọn event time và censor time độc lập theo exponential sao cho `P(T<=1)=0.2`, `P(C>=1)=0.5`. Xác suất quan sát positive là 0.14612, quan sát negative là 0.4. Prevalence trong tập biết nhãn thành **0.26756**, không phải 0.2. Positive xảy ra sớm được giữ lại, còn người chưa có event phải được theo dõi hết horizon mới vào nhóm negative.

Đã kiểm tra công thức bằng mô phỏng một triệu mẫu; xem [counterexample](../../results/haced_research_audit_20261029/independent_censoring_counterexample.json). Đây không phải ước lượng độ lệch của MIMIC. Nó bác bỏ lập luận tổng quát rằng “mask + giả định censoring độc lập” đủ để nhận diện population risk.

Một likelihood survival đúng với cơ chế quan sát, hoặc IPCW có giả định và trọng số phù hợp, là cách ước lượng khác. Chúng vẫn không tự giải quyết thiếu capture ngoài viện hoặc censoring phụ thuộc bệnh mà không được mô hình hóa. Chia loss của từng horizon cho tỷ lệ mask trung bình chỉ tái cân bằng contribution giữa các horizon; nó không biến BCE trên known-status subset thành IPCW nhận diện population risk.

### 2.6. Các mẫu và bệnh nhân cần được báo cáo theo đúng bước lọc

| Task | Raw index samples | Raw represented patients | Samples có ít nhất một mask=1 | Patients trong tập đó | Test samples thực sự đánh giá |
|---|---:|---:|---:|---:|---:|
| Stroke | 321,509 | 99,457 | 252,222 | 66,438 | 50,464 |
| AMI | 321,509 | 99,457 | 252,372 | 66,409 | 50,491 |
| AKI | 321,509 | 99,457 | 257,427 | 68,072 | 51,528 |

100,163 là số eligible patients ở bước trước, không phải số người có sample cuối cùng. 64,394 là raw test samples, trước khi drop all-zero masks. Patient split là điểm tốt, nhưng cần flow diagram thể hiện selection này; đánh giá chủ yếu diễn ra trên nhóm còn có thông tin kết cục theo quy tắc đang chọn. Xem [cohort denominators](../../results/haced_research_audit_20261029/cohort_denominators.csv).

### 2.7. Availability audit và preprocessing cần được hiểu trong phạm vi đã kiểm tra

Chỉ nhận completed admissions và lọc note theo `storetime` là những kiểm soát đáng giữ. Tuy nhiên, audit không có vi phạm theo các trường được kiểm tra chưa chứng minh mọi feature thực sự đã khả dụng tại landmark. Lab builder legacy chỉ đọc `charttime`, không đọc `storetime`; độ trễ ghi nhận kết quả lab chưa được kiểm tra tương tự notes. Chưa định lượng có bao nhiêu sample bị ảnh hưởng, nên không kết luận đã có post-index lab leakage. Lần audit này không đọc lại toàn bộ note JSONL hoặc bảng labevents rất lớn; các số note-exclusion trong paper chưa được tái đếm độc lập.

Lab được lấy median trong một đợt nằm viện; phép tổng hợp này làm mất thứ tự đo, peak và tốc độ thay đổi nội viện. Code nhóm nhiều item IDs theo lab concept, lấy unit đầu tiên và chưa có bước đổi đơn vị rõ trong hàm tổng hợp đó; cần audit phân bố đơn vị trước khi dùng chênh lệch giá trị làm “acute change”. Đây là kiểm tra còn thiếu, không phải kết luận rằng toàn bộ lab values sai. Vocab/top-K cũng nên fit train; việc dùng tần suất cohort-wide là transductive preprocessing không dùng nhãn, cần tách với leakage do đưa outcome vào feature. Lab normalization fit train là điểm đúng cần giữ.

Population thực nghiệm còn điều kiện có lịch sử nhập viện hoàn tất và một index admission tiếp theo. Kết quả không tự chuyển thành nguy cơ của người bệnh ngoại trú hoặc toàn dân. Độ dài lịch sử, missingness và tần suất quay lại có thể là tín hiệu của observation/utilization process, đồng thời là covariates dự báo hữu ích; cần phân biệt hai vai trò này thay vì tự gán chúng thành burden sinh học.

## 3. Kiến trúc có xác lập acute–chronic decomposition không?

### 3.1. Tên stream hiện mạnh hơn ràng buộc mà mô hình thực sự có

GRU có thể tích lũy nhiều loại thông tin, bao gồm bệnh cấp. Nó không có tiêu chuẩn độc lập buộc state phải biến thiên chậm hoặc biểu diễn persistent burden. Residual `x_t - g(c_(t-1))` cũng không phải innovation lâm sàng nếu `g` chưa được kiểm chứng là dự báo trạng thái mong đợi từ quá khứ. Hai nhánh có thể cùng mang target history, missingness, note vocabulary hoặc các feature hữu ích khác.

Có những nghiệm hoàn toàn hợp lệ với loss dự báo: `g` gần 0 làm acute gần bằng visit state; chronic cập nhật nhanh; cả hai mang thông tin trùng nhau để head chọn. Thêm decorrelation cũng không tự biến các chiều ẩn thành các khái niệm lâm sàng định danh được. Đây là vấn đề construct validity, vượt quá việc có hai tensor với hai tên khác nhau.

### 3.2. Reference “preceding” không chỉ nhìn các visit trước

HiTANet structured encoder dùng Transformer với padding mask nhưng **không có causal mask**. State tại visit trước đã nhìn các visit sau trong toàn bộ lịch sử pre-index, trước khi vào GRU. Dịch GRU state một bước không phục hồi một baseline chỉ phụ thuộc quá khứ tại visit đang xét.

Kiểm tra bằng trọng số lưu: giữ nguyên ba synthetic pre-index visits, chỉ đổi ICD ở visit 3; max absolute change ở encoded state visit 1 lần lượt là 0.0724/0.0658/0.0453 cho stroke/AMI/AKI. State visit 2 cũng đổi. Xem [architecture diagnostics](../../results/haced_research_audit_20261029/architecture_diagnostics.json).

Đây **không phải post-index leakage**: mọi visit trong kiểm tra vẫn trước thời điểm dự báo. Một encoder hai chiều trên lịch sử đã biết có thể hoàn toàn hợp lệ cho prediction. Vấn đề là dùng output đó để khẳng định residual tại từng visit đo surprise so với một reference chưa thấy visit ấy.

### 3.3. Gate có thể hỗ trợ prediction mà không giải thích prediction

Head nhận đồng thời `z_interval`, `z_chronic`, `z_acute`, `z_historical`, horizon embedding và disease query. Nếu trọng số head nối từ `z_interval` bằng 0, predictor vẫn dùng được các stream trực tiếp. Hơn nữa, mixture là phép trộn hidden vectors, không phải phép chia phần đóng góp của xác suất kết cục. Norm và cách mã hóa của từng vector ảnh hưởng vai trò thực tế của một gate coefficient.

Mixture có thể tạo tương tác phi tuyến hữu ích giữa horizon và các feature; nó không chứa dữ liệu bệnh nhân mới ngoài những inputs đã dùng để tính nó. Muốn xem gate có giúp predictive function hay không cần intervention và retraining controls. Muốn xem stream có ý nghĩa clinical acute/chronic cần một tiêu chuẩn lâm sàng khác nữa. Hai câu hỏi này phải tách ra.

### 3.4. Prior-aligned trend có bằng chứng thật, nhưng không phải discovered physiology

Prior chronic khi historical stream bị tắt là `[0.2222, 0.2778, 0.4706, 0.6471, 0.7647]`, sau khi renormalize các bộ hằng số ba stream. Cùng bộ này được dùng cho cả ba bệnh. Paper/supplement mô tả giá trị prior; không có ghi chép hiện có chứng minh thời điểm chốt prior so với validation/test hoặc lý do định lượng cho từng giá trị.

| Horizon | Prior chronic | Stroke mean ± SD | AMI mean ± SD | AKI mean ± SD |
|---|---:|---:|---:|---:|
| 7 | 0.2222 | 0.2582 ± 0.0088 | 0.2413 ± 0.0173 | 0.2651 ± 0.0860 |
| 30 | 0.2778 | 0.3164 ± 0.0101 | 0.2860 ± 0.0106 | 0.2989 ± 0.0649 |
| 90 | 0.4706 | 0.4800 ± 0.0087 | 0.4740 ± 0.0047 | 0.4828 ± 0.0412 |
| 180 | 0.6471 | 0.6804 ± 0.0082 | 0.6396 ± 0.0091 | 0.6340 ± 0.0541 |
| 365 | 0.7647 | 0.7910 ± 0.0091 | 0.7655 ± 0.0175 | 0.7509 ± 0.0454 |

SD là variation giữa các test indices, không phải uncertainty qua seed. Stroke/AMI có patient variation khá nhỏ so với trend theo horizon. Điều này phù hợp với một gate chủ yếu đi theo horizon/prior; chưa chứng minh patient conditioning là cần thiết. AKI biến thiên lớn hơn, vẫn cần đối chứng horizon-only để xác định lợi ích.

Score rankings cũng rất giống nhau giữa các horizon gần: Spearman 7–30 ngày khoảng 0.9994–0.9997 trên cả ba bệnh; 7–365 ngày là 0.9194/0.9732/0.9742 cho stroke/AMI/AKI. Nested targets có thể hợp lý dẫn đến ranking ổn định; chỉ số này không tự chứng minh gate thất bại. Nó cho thấy cần đo phần thay đổi dự báo thực tế, thay vì suy sự thích nghi mạnh chỉ từ một đường gate đổi theo horizon.

![Gate, prior và SD giữa các sample](../../results/haced_research_audit_20261029/figures/gates_and_prior.png)

Dùng prior không tự nó là vấn đề: inductive bias có thể hữu ích. Vấn đề xuất hiện khi dùng hành vi do prior khuyến khích làm bằng chứng độc lập xác nhận chính giả thuyết ấy. Tương tự, không có cơ sở cho quy luật đơn điệu acute-short/chronic-long ở mọi người và cả ba bệnh: chronic burden có thể rất quan trọng ngay lập tức, còn một biến cố cấp có thể để lại nguy cơ dài hạn.

### 3.5. Ablation labels và một số phần dư thừa cần gọi đúng tên

- **Acute-output-only vẫn chạy chronic GRU để tính residual.** Nó loại chronic summary khỏi readout, không loại toàn bộ chronic computation. Functional zero-chronic cũng không xóa sự phụ thuộc của acute residual vào GRU.
- **Shared đã có trong artifact.** Nhánh này dùng một base representation, bỏ decomposition, giữ nhiều phần khác của pipeline. Đây là đối chứng gần hơn TFT cho câu hỏi cơ chế, dù parameter count danh nghĩa giữ cả module không hoạt động và các cấu hình/budget chưa hoàn toàn đối ứng.
- Disease query có một hàng embedding trong ba mô hình được train riêng. Với head legacy, đóng góp `W_q q` có thể hấp thụ vào bias đầu tiên; kiểm tra số học khác logit dưới `4e-7`. Nó không cung cấp khả năng conditioning giữa các bệnh như một joint model.
- Historical stream bị tắt ở mô hình paper, nhưng một số module vẫn được khởi tạo/tính rồi zero. Số trainable parameters được báo theo `requires_grad` không đồng nghĩa số parameters thực sự ảnh hưởng loss.
- Không có note: attention có thể trả 0, nhưng `Linear(bias=True) -> ReLU` trong `note_proj` tạo offset khác 0. Trọng số lưu cho L2 offset khoảng 0.36–0.40. Do đó **exact structured-only path được mô tả trong paper không đúng với nhánh legacy**. Offset có thể đóng vai missing-note embedding hữu ích; đây là mismatch mô tả–implementation, chưa chứng minh nó gây giảm hay tăng performance.

Nguồn: [model.py](../../src/haced/model.py), [encoders.py](../../src/haced/encoders.py) và [diagnostics](../../results/haced_research_audit_20261029/architecture_diagnostics.json).

## 4. Hard negatives: giả thuyết hợp lý nhưng chưa được xác nhận đúng cách

Candidate legacy là OR của các heuristic từ target-related ICD/history, comorbidity, text mentions/rule-out/procedure-like strings, rồi yêu cầu không có observed positive ở bất kỳ horizon nào. Có explicit rule-out regex, nhưng không có hệ thống assertion/temporality/negation được thẩm định độc lập. Đây là **negative subgroup được làm giàu bằng luật**, không phải tập ca được xác nhận là model-hard hay clinical-confusable.

Ở test, pool chiếm khoảng 60.5–84.6% observed negatives tùy task/horizon: rộng đến mức “hard” chưa còn là một nhóm lỗi riêng biệt nếu không có kiểm chứng bổ sung.

Việc dùng nhãn để chọn negative supervision là hợp lệ. Main predictor không nhận trực tiếp `hard_negative_candidate`; kiểm tra code không thấy flag tương lai này đi vào predictor. Tuy nhiên, candidate selection toàn horizon loại cả người âm ở 7 ngày nhưng dương ở 365 ngày, dù họ là negative hợp lệ của bài toán 7 ngày. Hard-negative semantics và hiệu ứng ranking vì thế phụ thuộc định nghĩa selection, không chỉ clinical history.

### 4.1. Candidate có thực sự khó hơn không?

Tại cutoff test chọn để FPR toàn tập xấp xỉ 10% — **chỉ là thống kê mô tả, không phải validation-fixed deployment cutoff**:

| HACED, 7 ngày | FPR candidate | FPR ordinary negatives |
|---|---:|---:|
| Stroke | 11.63% | 5.72% |
| AMI | 11.26% | 4.30% |
| AKI | 9.04% | 11.46% |

Pool có enrichment theo checkpoint này trên stroke/AMI, nhưng **không có hướng đó trên AKI ở 7 ngày**. Ở 365 ngày FPR candidate cao hơn rõ trên cả ba bệnh. Đây là lý do cần xác nhận theo task/horizon và trên model độc lập, không tự coi tất cả candidate là “hard”. Khác biệt này cũng có thể do prior disease, tuổi, độ dài lịch sử và selection; cần đối chiếu trong các strata tương đương.

### 4.2. Ranking trong batch 4 tiếp xúc rất ít cặp trên bệnh hiếm

Một permutation train mô phỏng với batch size 4 cho thấy tỷ lệ batch có ít nhất một positive–candidate-negative pair ở bất kỳ horizon nào là **13.8% stroke, 21.2% AMI, 70.4% AKI**. Ở riêng 7 ngày: 8.7%/13.0%/52.5%. Đây là co-occurrence có thể tạo cặp, không phải phép đo hinge activation hoặc gradient thực tế.

Margin dùng chênh lệch sigmoid scores với `margin=0.02`; raw stroke/AMI scores thường rất nhỏ. Gradient của sigmoid phụ thuộc scale của score, nên hiệu lực ranking có thể bị chi phối bởi tối ưu hóa và calibration. Không thể đánh giá độ mạnh của loss chỉ từ hệ số 0.05. Cần log fraction eligible batches, active pair count, raw/weighted loss và gradient norm trước khi đổi luật hoặc tăng hệ số.

Kết quả no-ranking hiện **cao hơn full trên AMI và AKI**. Vì vậy chưa có cơ sở gọi ranking là một thành phần hiệu quả nhất quán. Thay heuristic ranking bằng một cơ chế phức tạp hơn trước khi xác định failure mode sẽ tiếp tục mở rộng số giả thuyết chưa được kiểm tra.

Nguồn: [subgroups](../../results/haced_research_audit_20261029/subgroups.csv), [batch coverage](../../results/haced_research_audit_20261029/ranking_batch_coverage.csv), [legacy rules snapshot](../../results/haced_research_audit_20261029/source_snapshot/src__sequence__mimiciv_stroke_v2.py).

## 5. Kết quả MIMIC nói gì khi tính lại từ prediction files?

### 5.1. Baseline và các biến thể quan trọng

Các số dưới là macro-AUPRC trên năm horizon, trung bình không trọng số theo horizon. Đây là các implementations/checkpoints trong repository, không phải khẳng định đã tái hiện tối ưu mọi phương pháp gốc.

| Model / variant | Stroke | AMI | AKI |
|---|---:|---:|---:|
| LSTM | 0.0713 | 0.1300 | 0.5097 |
| ODE-GAT | 0.0978 | 0.1730 | 0.5657 |
| ETHOS core-like | 0.0801 | 0.1551 | 0.5157 |
| HiTANet | 0.1144 | 0.1772 | 0.6048 |
| GT-BEHRT | 0.1170 | 0.1922 | 0.6172 |
| KEDGN | 0.0949 | 0.1675 | 0.5948 |
| CARER no-rationale, no-notes | 0.0997 | 0.1731 | 0.5824 |
| TFT-BCE | 0.1367 | 0.1941 | 0.5977 |
| Logistic hazard | 0.1485 | 0.2037 | 0.6153 |
| DeepHitSingle | 0.1457 | 0.2056 | 0.6100 |
| **HACED full** | **0.1595** | **0.2015** | **0.6212** |
| Shared, không decomposition | 0.1576 | 0.2054 | 0.6227 |
| Chronic-output-only | 0.1544 | 0.2042 | 0.6209 |
| Acute-output-only | 0.1635 | 0.1916 | Không có run |
| Không monotonic loss | 0.1511 | 0.1960 | 0.6065 |
| Không hard-negative ranking | 0.1566 | 0.2049 | 0.6238 |
| Không gate prior | 0.1406 | 0.2054 | 0.6227 |
| History logistic probe, fit mới | 0.1418 | 0.2280 | 0.5306 |

![So sánh macro-AUPRC](../../results/haced_research_audit_20261029/figures/macro_auprc_components.png)

**Stroke:** có tín hiệu tốt hơn TFT/hazard/DeepHit trong các checkpoint lưu, nhưng Shared gần full; acute-output-only còn cao hơn full. No-prior giảm mạnh ở run tương ứng chỉ chứng minh prior/optimization configuration đó quan trọng, chưa chứng minh physiological transition. Stroke three-stream cũ đạt 0.1393; một biến thể tách thời gian explicit `exp31_haced_ts_main` đạt 0.1567. Chưa có mẫu hình cho thấy thêm đủ stream/loss thì tốt hơn.

**AMI:** full thua Shared, chronic-output-only, no-ranking, no-prior, hazard, DeepHit và logistic probe. Bằng chứng hiện tại không ủng hộ full HACED là lựa chọn ưu tiên cho AMI. Logistic probe đạt AUC 0.8069 và R@10 0.4603 so với 0.7944/0.4404 của full; không chỉ AP đổi.

**AKI:** có tín hiệu structured/history mạnh và full tốt hơn nhiều baseline, nhưng Shared/no-ranking/no-prior tương đương hoặc cao hơn full. Chronic-output-only gần như giữ nguyên AP. Phần biểu diễn có giá trị dự báo; phần cần chứng minh là lợi ích tăng thêm của residual và routing.

### 5.2. Probe đơn giản giúp đặt lại mức kỳ vọng

Probe dùng `StandardScaler + unweighted L2 LogisticRegression`, `C=1`, không hyperparameter search, fit riêng trên train observed labels của từng horizon. Có 15 đặc trưng lấy từ lịch sử hoàn tất, giữ tail 50 visits: tuổi tại index, giới, số visits, history span, khoảng trống đến index, số diagnosis, prior stroke/AMI/AKI/coronary, hypertension, diabetes, AF/HF, atherosclerosis và renal burden. Không dùng diagnosis/lab/note từ index encounter làm predictor, không dùng target-derived HN flag.

Probe có age-at-index và explicit index gap mà legacy HACED thiếu; ngược lại, nó không có narrative notes hay lab trajectories. Do vậy **đây không phải matched-backbone ablation**, và chưa thể quy lợi ích AMI cho một feature cụ thể. Nó là kiểm tra rằng pipeline neural phức tạp chưa khai thác tốt hơn một bộ tóm tắt khá nhỏ của cùng nguồn lịch sử.

Một số hệ số train lớn thuộc prior target disease, age, history length/diagnosis count. Hệ số history length âm xuất hiện ở cả ba bệnh khi có các covariates còn lại; có thể phản ánh case mix/utilization/selection chứ không có nghĩa thêm một lần khám làm giảm nguy cơ. Đây là association, không phải clinical causal effect. Xem [protocol](../../results/haced_research_audit_20261029/probe_protocol.json) và [coefficients](../../results/haced_research_audit_20261029/history_probe_coefficients.csv).

### 5.3. Bất định theo bệnh nhân: cơ chế chưa được hỗ trợ

Đã thực hiện 1,000 paired patient-cluster bootstrap draws, seed 20261029; resample bệnh nhân rồi giữ tất cả indices/horizons của họ, dùng cùng draws cho mọi comparator. Số clusters là 13,232/13,239/13,569 cho stroke/AMI/AKI sau model-eligibility filtering.

| Contrast, Δ macro-AP = full trừ comparator | Stroke Δ [95% CI] | AMI Δ [95% CI] | AKI Δ [95% CI] |
|---|---|---|---|
| Shared | +0.00184 [-0.00468, +0.00829] | -0.00394 [-0.01266, +0.00337] | -0.00156 [-0.00490, +0.00169] |
| Chronic-output-only | +0.00509 [-0.00240, +0.01227] | -0.00270 [-0.01254, +0.00668] | +0.00024 [-0.00254, +0.00321] |
| Acute-output-only | -0.00398 [-0.01054, +0.00269] | +0.00990 [+0.00223, +0.01818] | Không có run |
| TFT-BCE | +0.02275 [+0.01269, +0.03247] | +0.00735 [-0.00480, +0.01783] | +0.02349 [+0.01769, +0.02923] |
| GT-BEHRT | +0.04252 [+0.02711, +0.05913] | +0.00926 [-0.00490, +0.02401] | +0.00396 [-0.00202, +0.01028] |
| History logistic probe | +0.01772 [+0.00065, +0.03549] | -0.02649 [-0.04604, -0.00601] | +0.09056 [+0.08064, +0.10116] |

![Khoảng bootstrap theo bệnh nhân](../../results/haced_research_audit_20261029/figures/mechanism_bootstrap.png)

Không thể kết luận “hai mô hình tương đương” chỉ vì CI chứa 0. Kết luận đúng là các run này chưa phân biệt chắc lợi ích full so với Shared/chronic. Cũng không nên nhắc chung rằng mọi AKI gain đều không có tín hiệu: full–TFT có CI dương; full–GT-BEHRT, comparator mạnh hơn về AKI AP, thì chưa rõ.

Các CI **conditional on trained checkpoints**, chưa chứa training-seed uncertainty, tuning/model-selection uncertainty hay multiplicity correction. Chúng không xử lý sai nhãn hoặc sai estimand. Nhiều variant đã được đánh giá trên cùng test, nên kết quả là audit thăm dò, không phải bộ kiểm định xác nhận mới. Nguồn: [patient_bootstrap.csv](../../results/haced_research_audit_20261029/patient_bootstrap.csv).

### 5.4. Baseline parity chưa đủ để quy kết cải thiện cho decomposition

Bảy baseline structured gồm LSTM, ODE-GAT, ETHOS core-like, HiTANet, GT-BEHRT, KEDGN và CARER trong bảng paper không nhận notes. CARER là phiên bản tắt notes/rationale, không phải bản đầy đủ của phương pháp gốc. TFT, các additional multimodal baselines và HACED có note encoder/fusion liên quan, nhưng head/capacity/objective khác nhau.

Theo log, HACED có 2,051,404 parameters mang `requires_grad`; TFT có 15,482,116; hazard/DeepHit có 321,608. Longformer frozen khoảng 148.66 triệu parameters ngoài phần đó. Không được suy runtime/memory từ trainable count vì note inference vẫn tốn tính toán, và một phần parameters của HACED không tham gia functional path của variant.

Quan trọng hơn, **các run TFT và DeepHit hiện chỉ có một epoch được ghi**, trong khi full HACED stroke/AMI/AKI có 7/7/9 epoch trong log và chọn checkpoint ở epoch 1/1/3 (zero-based). Nhiều ablation AMI/AKI chỉ có 3 epoch. Không phải cứ cap cấu hình cùng bằng 50 là realized training budget giống nhau. Chưa xác định nguyên nhân dừng một epoch, nhưng không thể coi các run đó là bằng chứng hoàn chỉnh về baseline đã được tối ưu đến cùng.

### 5.5. Survival runs cũ không bác bỏ survival modeling

| Stroke survival family | Macro-AP | Macro-Brier |
|---|---:|---:|
| `exp09_haced_surv_no_historical` | 0.1268 | 0.04062 |
| `exp10_haced_surv_full` | 0.1374 | 0.04021 |
| `exp11_haced_bce_full_head_ablation` | 0.1475 | 0.04136 |

Các run này khác family paper về nhiều auxiliary losses; không phải so sánh chỉ thay một likelihood. Piecewise-exponential loss cũ nhận event time 0. Khi `t=0`, contribution event là `-log(lambda_0)` và không có exposure dương của sample đó. Nhãn có một khối lượng lớn tại zero trong khi continuous-time model không có index-event atom; đây là mismatch cần xử lý. Nó có thể tạo động lực đẩy rate đầu lên, **chưa có bằng chứng từ audit này rằng training thực tế đã diverge vì lý do đó**.

Hazard likelihood có CDF đơn điệu và xử lý được exposure/censoring khi observation model được định nghĩa phù hợp; masked BCE + penalty là một lựa chọn khác với các giới hạn đã nêu. Không có lý do coi kết quả survival cũ thấp hơn là bằng chứng nguyên lý rằng survival không phù hợp. MOTOR là một tiền lệ time-to-event đáng đặt trong bối cảnh, không phải giải pháp tự động cho thiếu capture ngoài viện. [MOTOR, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/b36554b97da741b1c48c9de05c73993e-Abstract-Conference.html).

## 6. Raw scores chưa phải absolute cumulative risks

Với positive weight `w`, nghiệm tối ưu lý tưởng của weighted BCE là

\[
s^*(x)=\frac{w p(x)}{1-p(x)+w p(x)},
\]

trong đó `p` trước hết là xác suất trong quần thể/điều kiện quan sát mà loss đang ước lượng. Nó không trực tiếp là population clinical risk. `w` khác nhau theo horizon, nên penalty trên thứ tự scores còn so sánh những thang biến đổi khác nhau. Bảo đảm thứ tự số không đủ bảo đảm cumulative probabilities được hiệu chuẩn.

Tuy nhiên, score hiện tại **không đơn thuần mang sai lệch inflation như nghiệm lý tưởng**. Stroke/AMI lại underpredict rất mạnh trên observed labels:

| Test 7 ngày | Observed prevalence | Mean raw score | Brier skill so với constant fit train |
|---|---:|---:|---:|
| Stroke | 2.3898% | 0.1938% | -1.42% |
| AMI | 3.3729% | 0.2884% | -1.55% |
| AKI | 19.5098% | 26.9379% | -3.91% |

Brier skill dùng constant là prevalence observed của train tại horizon tương ứng, không fit test. Trung bình Brier skill theo năm horizon của full stroke/AMI lần lượt khoảng -2.67%/-2.48%; AKI dương 12.60%. AP và calibration đang đánh giá những thuộc tính khác nhau.

![Mean score và prevalence](../../results/haced_research_audit_20261029/figures/raw_score_scale.png)

Ở stroke 7 ngày, weighted BCE test của checkpoint là 5.84, trong khi constant score 0.5 có weighted BCE 1.38; AMI là 5.10 so với 1.33. Đây là diagnostic cho thấy checkpoint AP-selected còn xa một nghiệm loss tốt trên test, không phải đề xuất dùng score 0.5 cho lâm sàng. Log stroke cũng cho thấy train/validation loss tăng qua những epoch đầu dù AP cải thiện. Batch 4, rare-positive gradient, clipping từng batch, Adam và chọn checkpoint chỉ bằng AP là các nguyên nhân cần thử kiểm soát; chưa có bằng chứng xác định riêng yếu tố nào gây ra tình trạng này.

Post-hoc calibration có thể sửa một phần scale khi được fit đúng trên validation riêng, nhưng không sửa được event timing, ascertainment hoặc cohort selection. [Van Calster et al., calibration methodology](https://link.springer.com/article/10.1186/s12916-019-1466-7).

**Cần sửa lại cách hiểu metric trước đây:** code `recall_at_fpr` tính ROC trực tiếp trên tập đang đánh giá và nội suy TPR tại FPR=0.10. Vì vậy R@10 trong summary là **test-ROC discrimination statistic**, không phải recall tại ngưỡng chốt trên validation. Một số phần paper/supplement và diễn giải rebuttal trước đây đã đi theo mô tả validation threshold; source hiện có không xác nhận mô tả ấy. Metric vẫn có giá trị đánh giá ranking, nhưng không mô phỏng một chính sách cảnh báo đã cố định trước test.

Trong mô tả test tại cutoff FPR xấp xỉ 10%, PPV stroke 7 ngày khoảng 9.2%, AMI 13.4%. Mỗi 1,000 negatives sẽ có khoảng 100 false alerts ở một lần dự báo; khi lặp dự báo cần đo thêm alerts/người/ngày và lead time. Không thể kết luận actionability chỉ từ R@10 hoặc gọi AP thấp là vô dụng mà chưa xét prevalence, hành động và chi phí sai lầm cụ thể.

## 7. Những số liệu chưa tái lập từ PDF

Main full-model AP khớp artifact. Tuy nhiên, các ablation AMI/AKI sau không khớp ở độ chính xác được in:

| Task / ablation | AP trong Table 2 | AP tính lại từ artifact tương ứng |
|---|---:|---:|
| AMI no ranking | 0.1988 | 0.204881 |
| AMI no prior | 0.1991 | 0.205406 |
| AMI chronic-only | 0.1977 | 0.204185 |
| AKI no ranking | 0.6179 | 0.623805 |
| AKI no prior | 0.6190 | 0.622664 |
| AKI chronic-only | 0.6186 | 0.620919 |

Khác biệt không chỉ do làm tròn; một số ô làm đổi hướng kết luận full có hơn ablation hay không. Supplement Table 6 full-model tolerance-aware pair violation của AMI là 0.0611% trong PDF so với 0.115124% tính lại; AKI là 0.0819% so với 4.558424%. Any-violation AKI là 0.2704% so với 13.530904%. Đã dùng đúng eligible adjacent pairs, tolerance `1e-3` và mẫu số sample có ít nhất một eligible pair như supplement mô tả.

Đối với AKI, no-monotonic run có tolerance-aware pair violation khoảng 0.1470%, thấp hơn full 4.5584%. Như vậy artifact hiện có còn làm đổi hướng nhận xét rằng penalty đã giảm violations trên mọi bệnh. Ngân sách/optimization khác nhau chưa cho phép quy toàn bộ chênh lệch cho riêng penalty. Một lưu ý khác: zero violations đạt được dễ dàng bằng constant scores; tolerance tuyệt đối `1e-3` còn phụ thuộc scale của raw score đang rất nhỏ trên stroke. Cần xét cùng proper loss và calibration, không coi monotonicity đơn lẻ là chứng nhận cumulative risk tốt.

Table 1 còn có AMI LSTM R@10 0.2010 so với artifact 0.299364; AKI ETHOS 0.3414 so với 0.314156. Chưa có provenance đủ để xác định PDF dùng run/version khác hay bước xuất bảng bị sai. **Không suy diễn động cơ. Không tự sửa artifact để khớp PDF.** Cần tìm lại nguồn chính xác của từng ô, lưu hash, hoặc công khai đính chính số chưa tái lập được trong tài liệu nghiên cứu tiếp theo.

Bảng đối chiếu có cả các ô khớp và không khớp: [paper_artifact_reconciliation.csv](../../results/haced_research_audit_20261029/paper_artifact_reconciliation.csv). Đây chưa phải kiểm tra mọi con số/figure trong PDF; các hàng ngoài phạm vi đối chiếu không mặc nhiên được xác nhận.

## 8. Code hiện tại đã cải thiện gì, và chưa giải quyết gì?

Không nên đánh đồng kết quả lịch sử với mọi nhánh đã bổ sung sau đó. Repository hiện có các hướng chỉnh sửa thực chất:

| Nhánh hiện có | Điểm đã xử lý về phép tính | Điều chưa được xác nhận bởi kết quả MIMIC cũ |
|---|---|---|
| M1 clinical/time features | Recency anchor về index, fractional time, age update, missingness/gap rõ hơn | Nhãn/onset/capture, ý nghĩa residual, hiệu quả tăng thêm qua matched experiment |
| ControlledFusion | Gating theo note availability, modality dropout, nhánh không note dùng normalized structured state | Modality benefit độc lập; gate coefficient vẫn không phải causal attribution |
| Gradient accumulation / NLL guard | Effective batch và tiêu chuẩn chọn AP có ràng buộc loss rõ hơn | Chưa thể quy lỗi legacy cho một cơ chế tối ưu cụ thể; pair loss vẫn chỉ tạo cặp trong microbatch |
| EventTimeHead / M2R | Có index-event atom, conditional hazard slots, CDF đơn điệu | Vẫn là canonical admission timestamp; observation/censoring trong bin và ngoài viện cần kiểm tra riêng |
| Postdischarge v3.1 | Task discharge landmark và strictly future outcome được mô tả rõ hơn | Chưa phải xác nhận hồi cứu cho nhãn MIMIC admission-indexed hoặc acute–chronic semantics |

`EventTimeHead` dùng các observed conditional slots, bỏ supervision sau event hoặc trong bin chưa biết nhãn. Đó là thay đổi có ý nghĩa, nhưng không tự chứng minh likelihood đúng cho continuous censoring bên trong bin: giữ positives được biết sớm nhưng chỉ giữ negatives có đủ quan sát đến cuối bin có thể vẫn tạo selection. Cần chỉ rõ observation/discretization assumptions hoặc likelihood có partial exposure/censoring weights phù hợp; không coi tên “event_time_likelihood” là bằng chứng thống kê.

Một chi tiết đáng kiểm tra: gate prior hiện chọn theo **số hàng horizon**, không theo giá trị thời gian. Với 3 horizons, code fallback về uniform prior; với 5 horizons khác, bộ hằng số cũ vẫn được dùng. Vì thế prior 7–365 ngày không tự mang ý nghĩa tương đương khi chuyển sang 6–72 giờ. Cấu hình task mới cần ghi rõ quyết định này và có đối chứng.

Đã đọc [báo cáo eICU mortality hiện có](../haced_eicu_mortality_external_hospital_results.md): task mới có landmark nội viện, endpoint tử vong, hospital holdout và quy tắc competing discharge rõ hơn. Đây là hướng nghiên cứu bổ sung có ích. Tuy nhiên, đó là huấn luyện trên các bệnh viện eICU rồi đánh giá bệnh viện eICU giữ lại, không phải validation checkpoint MIMIC stroke/AMI/AKI sang cùng endpoint ở nơi khác. Báo cáo cũng ghi full chạy 11 epoch, các ablation/TFT một epoch; chưa dùng để xác nhận causal component effect. Chuyển “chronic” từ burden nhiều lần nhập viện sang nền trong vài giờ cũng cần validation khái niệm riêng. Phần eICU ở đây chỉ đối chiếu báo cáo/code, chưa tái dựng độc lập cohort hoặc metric như phần MIMIC.

## 9. Cách tiếp thu reviewer thành chương trình nghiên cứu

### 9.1. Chọn một task contract có thể quan sát và sử dụng được

Trước khi sửa model, cần quyết định bác sĩ sẽ dùng dự báo ở đâu và cho hành động gì. Ba hướng dưới đây là những bài toán khác nhau; không nên trộn chúng chỉ vì cùng xuất được vector năm horizon.

| Hướng nghiên cứu | Landmark và target | Điều kiện phải làm rõ |
|---|---|---|
| Dự báo chẩn đoán/đợt có mã target tại admission từ lịch sử | Nhập viện hiện tại; target là hospital-coded status/admission | Thừa nhận diagnostic/status forecasting; không gọi onset prediction; kiểm chứng vai trò ngoài clinical workflow |
| Biến cố/target hospitalization sau xuất viện | Landmark lúc xuất viện; event strict sau landmark | Eligible at-risk, first recorded vs recurrent, adjudication/washout, death và capture ngoài viện |
| Deterioration trong đợt nằm viện | Landmark cố định/dynamic sau một khoảng quan sát; event mới sau landmark | Onset timestamp đáng tin, chỉ dùng thông tin đã khả dụng, discharge/death, lead time và alert burden |

Ưu tiên task có nhãn thời gian và follow-up đáng tin nhất, không buộc stroke/AMI/AKI phải chung một phenotype hoặc timescale. Với MIMIC-only, cần chấp nhận giới hạn của recorded-hospitalization endpoint; nếu muốn absolute stroke risk sau xuất viện, thêm liên kết registry/follow-up hoặc một cohort có capture thích hợp có thể quan trọng hơn thiết kế neural mới.

Task specification phải ghi ít nhất: prediction timestamp; feature availability; at-risk criteria; event definition/timestamp; incident/recurrent rules; horizon boundaries; death/competing event; observation/censoring; population mục tiêu; đơn vị đánh giá và ngưỡng/alert policy. Clinical expert nên xem các ca điển hình và các ca ranh giới trước khi freeze builder.

### 9.2. Thiết lập mức nền trước khi thử lại cơ chế

Giữ một lịch sử thăm dò riêng và một assessment set mới chưa dùng để thiết kế. Các thay đổi dựa trên audit này không còn độc lập với test hiện tại. Nếu dùng temporal split của MIMIC, không chia đơn giản theo năm đã de-identify giữa bệnh nhân: dịch ngày là theo từng bệnh nhân; có thể dùng original-year-group phù hợp và mô tả độ phân giải, hoặc một cohort đánh giá khác. [MIMIC-IV 3.1 data description](https://physionet.org/content/mimiciv/3.1/).

Trên task đã chốt, bắt đầu bằng một bộ nhỏ:

1. Prevalence/risk-history logistic và một baseline tabular có nonlinear interaction phù hợp.
2. Một shared temporal encoder với cùng inputs và một head proper BCE/hazard phù hợp với observation contract.
3. Direct concatenation của temporal summaries, chưa thêm gate prior hay HN ranking.
4. HACED core chỉ khi có câu hỏi rõ mà những baseline này chưa xử lý được.

Dùng cùng modality, availability/truncation, normalization/vocab fit train, selection rule, ngân sách search và đủ thời gian hội tụ. Đối với mô hình khác tốc độ/capacity, cùng số epoch không tự bảo đảm công bằng; phải công bố realized steps, early-stop rule và resource budget. Pilot kiểm tra optimization trước, sau đó dùng khoảng 3–5 seeds cho các contrast quyết định nếu nguồn lực cho phép. Log data loss, từng aux loss, score scale, positive counts, clipping/gradient norms và active pairs.

### 9.3. Tách ba giả thuyết có thể bị bác bỏ

| Giả thuyết | Đối chứng quyết định | Bằng chứng cần ngoài macro-AP | Khi nào bỏ hoặc thu hẹp |
|---|---|---|---|
| Residualization có ích | Residual vs recent-only vs generic two-stream; cùng backbone/inputs/loss, capacity và budget kiểm soát | Case/visit có acute change hoặc stable burden được đánh giá độc lập; prefix-only reference nếu gọi là innovation | Nếu matched controls bằng hoặc tốt hơn, không giữ residual chỉ vì câu chuyện đẹp |
| Patient–horizon routing có ích | Direct concat; learned horizon-only gate; fixed/flat/prior/reversed/no-prior; mixture-only vs direct-stream readout | Gate perturbation/patient shuffle trong cùng horizon, prediction sensitivity, calibration và subgroup effect | Nếu patient conditioning không thêm ích, dùng horizon-only/simple head; nếu gate không cần cho output, không dùng nó giải thích output |
| Hard-negative ranking sửa failure mode thật | No ranking; random-negative ranking; heuristic/mined negatives với exposure/sampling tương ứng | Confusability trên một model khác và clinical review; FP giảm mà không mất recall/PPV ở target population | Nếu lợi ích chỉ xuất hiện trong pool tự định nghĩa hoặc mất trên whole cohort, bỏ claim hoặc bỏ loss |

Đây là thứ tự thí nghiệm để giảm số giả thuyết, không phải yêu cầu chạy toàn bộ grid ngay lập tức. Trước tiên thử full vs Shared/direct-concat với task và optimization đúng. Chỉ mở rộng residual/gate grid nếu contrast đó cho thấy tín hiệu đủ lớn và ổn định.

Nếu muốn nghiên cứu “innovation”, một lựa chọn là predictor của trạng thái mong đợi từ prefix và một residual được định nghĩa rõ. Nhưng dự báo tốt next observed state vẫn không đồng nghĩa normal physiology hay acute pathology. Cần target/annotation tương ứng; không thay thiếu validation bằng thêm một reconstruction/decorrelation loss rồi đổi tên tensor.

Multi-timescale và multi-horizon clinical modeling đã có tiền lệ như [AdaCare](https://ojs.aaai.org/index.php/AAAI/article/view/5427) và [DeepAlerts](https://ojs.aaai.org/index.php/AAAI/article/view/5417). Khoảng trống nghiên cứu cần cụ thể hơn “dùng nhiều timescales”: residual nào, trong task nào, giúp xử lý failure mode nào mà control đơn giản không làm được?

### 9.4. Đánh giá quyết định lâm sàng và đặt tiêu chuẩn dừng

Primary comparison nên được chốt trước khi xem assessment mới, với mức lợi ích tối thiểu có ý nghĩa dựa trên workflow/prevalence/alert budget, thay vì chỉ yêu cầu AP tăng một lượng rất nhỏ. Báo cáo patient-cluster CI và training-seed variance như hai nguồn bất định khác nhau; không dùng `std=0` của single fold để mô tả độ ổn định.

Bên cạnh discrimination, cần calibration theo horizon, proper loss/Brier phù hợp censoring, calibration intercept/slope khi có thể ước lượng, validation-fixed operating points, PPV/recall tại alert budget và lead time tới event được xác nhận. Phân tích prior/no-prior disease, gap/history length, note availability và site để biết mô hình đang nhận ra recurrence/utilization hay một tín hiệu lâm sàng mới. Modality contribution phải có **retrained structured-only vs multimodal**; che note ở inference chỉ đo phụ thuộc của checkpoint dưới intervention có thể out-of-distribution.

Nếu full không vượt control đơn giản một cách ổn định ở những tiêu chí đã chốt, chọn control đơn giản. Nếu predictive gain có nhưng clinical semantics không được xác nhận, gọi đúng là hai predictive representations hoặc một routing inductive bias. Một kết quả phủ định cơ chế và một task/dataset được xác định tốt vẫn là tiến bộ nghiên cứu đáng giữ lại.

## 10. Những việc cần ưu tiên ngay

1. **Freeze và truy nguyên artifact.** Đối chiếu các ô PDF lệch, tạo bảng trực tiếp từ prediction files, lưu config/CLI/commit/data/checkpoint hashes; chưa dùng bảng chưa tái lập làm cơ sở thiết kế.
2. **Chốt clinical task và observation contract.** Rà onset/day-0, incident/recurrent phenotype, death và capture. Vẽ timeline và kiểm tra ca ranh giới cùng người có chuyên môn.
3. **Dựng baseline đơn giản và sửa quy trình tối ưu.** Recency đúng landmark, loss/selection phù hợp mục tiêu, modality parity, đủ realized budget; theo dõi gradient và score calibration.
4. **Chỉ giữ một câu hỏi cơ chế ở vòng thử đầu.** Ưu tiên core HACED vs Shared/direct concat, nhiều seed và patient uncertainty trên task mới. Chưa thêm loss để “ép” biểu đồ trông hợp giả thuyết.
5. **Đánh giá mới trước khi khẳng định.** Dùng holdout thích hợp chưa tham gia thiết kế; chỉ sau đó quyết định giữ residual, gate hoặc ranking.

## Phụ lục: tái lập audit

Các script mới chỉ đọc thí nghiệm cũ. Không sửa model/training code, dataset cũ, PDF hoặc kết quả đã lưu. Public aggregate artifacts không chứa patient/sample IDs; cache tái dựng cohort nằm riêng trong thư mục local `restricted`, không đưa vào tài liệu chia sẻ.

```bash
python tools/audit_haced_research.py all
python tools/audit_haced_architecture.py
python tools/report_haced_research_audit.py
```

Hai lệnh đầu khác mục đích: `all` kiểm kê/tái dựng/fit probe/bootstrap; architecture diagnostics cần PyTorch CPU để đọc trọng số. Các bước tốn thời gian có thể chạy riêng bằng `inventory`, `cohort`, `compare`. Cache cohort chỉ phù hợp snapshot dữ liệu hiện tại; cần xóa hoặc đổi output directory khi đổi builder/data để tránh tái dùng cache cũ.

Môi trường dùng cho lần audit này nằm trong `/tmp/haced_audit_env`; phiên bản cụ thể và Git revision lưu ở [environment.json](../../results/haced_research_audit_20261029/environment.json). Bootstrap không chạy GPU và không train lại neural baselines. Các plots có cả PNG/PDF để dùng độc lập.

Các bảng tra cứu bổ sung: [macro metrics](../../results/haced_research_audit_20261029/macro_recomputed.csv), [cohort theo horizon](../../results/haced_research_audit_20261029/cohort_horizons.csv), [gate behavior](../../results/haced_research_audit_20261029/gate_behavior.csv), [monotonicity](../../results/haced_research_audit_20261029/monotonicity.csv), [saved-summary reconciliation](../../results/haced_research_audit_20261029/saved_metric_reconciliation.csv), [sample compatibility](../../results/haced_research_audit_20261029/sample_compatibility.csv).
