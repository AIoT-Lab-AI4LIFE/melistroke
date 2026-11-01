# HACED trên eICU: dự báo tử vong nội viện tại các bệnh viện giữ lại để kiểm thử

Tài liệu tổng hợp bộ `data/eicu_mortality_external_hospital` và 13 thí nghiệm đã lưu trong `results/haced/eicu_mortality_external_hospital`: HACED, 8 baseline và 4 ablation. Số liệu lấy từ artifact thực nghiệm; không huấn luyện lại mô hình. Các thống kê dataset bổ sung được tính trên toàn bộ JSONL; monotonicity, gate, đánh giá hard-negative và bootstrap CI được tính thêm từ các dự đoán đã lưu. Bootstrap chi tiết nằm ở mục 6.

**Kết quả chính:** HACED đạt macro-AUPRC **0.2254**, macro-AUC **0.9020** và Recall@FPR10 **0.7277**; baseline mạnh nhất theo ba metric này là CARER. **Giới hạn thực nghiệm cần đi cùng bảng ablation:** HACED chạy 11 epoch, chọn checkpoint ở epoch 6; cả bốn ablation và TFT-BCE chỉ chạy 1 epoch. Các chênh lệch này chưa phải ước lượng tác động thành phần dưới cùng ngân sách huấn luyện.

## 1. Bài toán bổ sung và quan hệ với HACED hiện có

Trong [paper HACED](25893_HACED_Horizon_Aware_Acut.pdf) và [Technical Supplement](TechnicalSupplement.pdf), mô hình dự báo stroke/AMI/AKI ở 7, 30, 90, 180 và 365 ngày trên lịch sử nhiều lần nhập viện của MIMIC. Thí nghiệm này mở rộng sang **tử vong nội viện đa chân trời theo giờ**, sử dụng diễn tiến trong cùng một đợt nằm viện của eICU và đánh giá trên các bệnh viện không xuất hiện trong train/validation.

Một mẫu là cặp **đợt nằm viện–landmark**. Landmark nằm ở 24, 48 hoặc 96 giờ sau lần vào ICU đầu tiên của đợt nằm viện. Người bệnh phải còn sống và còn nằm trong bệnh viện tại landmark; không bắt buộc còn nằm ICU. Mỗi mẫu có năm đầu ra tích luỹ cho **6, 12, 24, 48 và 72 giờ tiếp theo**. Landmark 24/48/96 giờ và horizon 6/12/24/48/72 giờ là hai trục khác nhau.

Với landmark \(t_i\), horizon \(h_k\), thời điểm kết thúc đợt nằm viện \(d_i\) và trạng thái xuất viện \(s_i\):

\[
y_{ik}=\mathbf{1}\{s_i=\text{Expired},\ t_i<d_i\leq t_i+h_k\}.
\]

- `death_time_source=hospital_discharge`: thời gian tử vong được đại diện bằng `hospitaldischargeoffset` của đợt nằm viện có trạng thái `Expired`. Đây là **proxy ghi nhận**, không phải thời điểm tử vong chính xác đã được xác minh; sai số đặc biệt có ý nghĩa với horizon ngắn.
- Xuất viện với trạng thái `Alive` là kết cục cạnh tranh và được gán âm ở mọi horizon, kể cả xuất viện trước khi hết horizon. Một ca tử vong xảy ra sau horizon cũng âm tại horizon đó. Không suy diễn kết cục sau xuất viện/chuyển sang bệnh viện khác.
- Do endpoint chỉ thuộc đợt nằm viện đã biết kết cục, **toàn bộ mask của năm horizon bằng 1**. Không áp dụng quy tắc mask do thiếu theo dõi dài hạn của bài toán MIMIC.
- Nếu ICU đã ghi nhận `Expired` trước hoặc đúng landmark, mẫu tại landmark đó bị loại dù proxy kết thúc nằm viện muộn hơn.

Đây là đánh giá khả năng khái quát tới bệnh viện giữ lại **sau khi huấn luyện trên các bệnh viện eICU khác**. Thí nghiệm không đánh giá trực tiếp checkpoint đã huấn luyện trên MIMIC sang eICU. Trong bối cảnh này, chronic stream biểu diễn nền/burden tích luỹ trong đợt nằm viện, còn acute stream biểu diễn đổi mới so với diễn tiến trước đó.

## 2. Xây dựng dataset

### 2.1. Nguồn, cohort và chia dữ liệu

Nguồn là **eICU-CRD 2.0**. Dữ liệu gốc có 200,859 ICU stays, 166,355 đợt nằm viện, 139,367 người bệnh và 208 bệnh viện. Builder nhóm các ICU stays theo `patienthealthsystemstayid`, đồng bộ offset về đồng hồ của cùng đợt nằm viện và giữ người trưởng thành từ 18 tuổi có kết cục nội viện hợp lệ, thứ tự thời gian hợp lệ và ít nhất một landmark đủ điều kiện. Tuổi `>89` được mã hoá thành 90.

Trước khi lọc cohort/kết cục, builder loại **4,070 người xuất hiện ở nhiều bệnh viện** trong toàn bộ `patient.csv`, tương ứng 10,595 đợt nằm viện. Các lý do loại tiếp theo được ghi tuần tự trong manifest: 1,374 đợt không rõ kết cục bệnh viện; 2,290 có thứ tự nhập/xuất viện không hợp lệ; 2,092 có ICU discharge sau hospital discharge; 133 có ICU `Expired` nhưng bệnh viện không ghi `Expired`; 531 không rõ tuổi hoặc dưới 18; 12,200 không còn landmark hợp lệ.

Bệnh viện được phân vào train/validation/test theo số đợt đủ điều kiện và ID bệnh viện, với seed **42**, tỷ lệ mục tiêu **70/10/20 theo số đợt nằm viện**; không sử dụng nhãn để phân chia. Mọi đợt của cùng người bệnh thuộc một partition. Cohort cuối gồm **119,910 người, 137,140 đợt nằm viện, 338,861 mẫu và 207 bệnh viện**.

| Partition | Bệnh viện | Người bệnh | Đợt nằm viện | Mẫu landmark |
|---|---:|---:|---:|---:|
| Train | 149 | 83,843 | 95,991 | 237,089 |
| Validation | 18 | 11,927 | 13,722 | 33,923 |
| Test | 40 | 24,140 | 27,427 | 67,849 |
| Tổng | 207 | 119,910 | 137,140 | 338,861 |

Số mẫu tại landmark 24/48/96 giờ lần lượt là **137,140 / 119,132 / 82,589**. Có **132,693 mẫu (39.16%)** được dự báo khi người bệnh đã ra ICU nhưng vẫn còn trong bệnh viện. Vì vậy, endpoint và risk set được định nghĩa ở cấp bệnh viện.

### 2.2. Nhãn và mức mất cân bằng

Mỗi ô bên dưới là **số mẫu dương (tỷ lệ %)**. Đây là số mẫu–horizon dương; một người/đợt nằm viện có thể đóng góp nhiều landmark, nên không diễn giải các số này thành số người tử vong riêng biệt.

| Horizon | Toàn cohort, N=338,861 | Train, N=237,089 | Validation, N=33,923 | Test, N=67,849 |
|---|---:|---:|---:|---:|
| 6 giờ | 1,028 (0.3034%) | 720 (0.3037%) | 91 (0.2683%) | 217 (0.3198%) |
| 12 giờ | 1,987 (0.5864%) | 1,374 (0.5795%) | 188 (0.5542%) | 425 (0.6264%) |
| 24 giờ | 3,839 (1.1329%) | 2,682 (1.1312%) | 374 (1.1025%) | 783 (1.1540%) |
| 48 giờ | 6,822 (2.0132%) | 4,725 (1.9929%) | 684 (2.0163%) | 1,413 (2.0826%) |
| 72 giờ | 9,250 (2.7297%) | 6,402 (2.7003%) | 939 (2.7680%) | 1,909 (2.8136%) |

### 2.3. Đặc trưng và kiểm soát thời gian

Lịch sử chỉ lấy từ **cùng đợt nằm viện**, chia thành các cửa sổ **4 giờ**, giữ tối đa **50 cửa sổ gần landmark nhất** (tối đa 200 giờ). Cửa sổ bắt đầu từ thời gian nhập viện hoặc phần lịch sử còn lại sau cắt ngắn. Timestamp của mỗi bước là **cuối cửa sổ**, nên recency của bước cuối bằng 0. Không tạo một lượt khám tiền sử giả và không ghép lịch sử giữa các đợt nằm viện mà eICU không xác định được thứ tự thời gian.

Các nguồn đặc trưng gồm `diagnosis`, `admissionDx`, `pastHistory`, `treatment`, `carePlanGeneral`, `physicalExam`, `medication`, `allergy`, một số mục có cấu trúc của `note`, và `lab`; `patient` cung cấp định danh, nhân khẩu học và endpoint. Đầu vào chính:

- **Mã/khái niệm:** vocab gồm 2,229 mục, fit từ các mẫu train đã phát sinh. Vocab chứa ICD và các concept từ admission diagnosis/past history, kể cả fallback theo nội dung diagnosis; không phải toàn bộ đều là mã ICD chuẩn. Cấu hình mô hình giữ 256 mục đầu và một bucket `OTHER`, tổng **257 kênh**.
- **Xét nghiệm:** 15 biến — creatinine, BUN, sodium, potassium, chloride, bicarbonate, anion gap, glucose, WBC, hemoglobin, platelet count, albumin, total bilirubin, lactate và pH — cùng mask quan sát. Chỉ giữ giá trị số, đơn vị tương thích và trong khoảng hợp lý được khai báo. Mỗi cửa sổ chọn phép đo có thời gian lâm sàng muộn nhất trong các giá trị đã khả dụng; không carry-forward giữa cửa sổ ở bước build. Chuẩn hoá xét nghiệm chỉ fit trên train.
- **Nhân khẩu học:** 8 kênh gồm tuổi chuẩn hoá, hai chỉ báo giới tính và năm chỉ báo chủng tộc. Cộng với mã và xét nghiệm/mask, đầu vào structured cơ bản có **295 chiều**, cùng thông tin thời gian.
- **Văn bản:** các concept có cấu trúc được tuần tự hoá thành **pseudo-notes**, có nhãn nguồn và `new`/`previously documented`; không phải narrative notes như MIMIC-IV-Note. Diagnosis/past history đã biết được giữ làm ngữ cảnh; các nguồn khác dùng ngữ cảnh 24 giờ. Ngân sách tối đa 2,000 ký tự/cửa sổ; HACED tokenize tối đa **256 token/cửa sổ**.
- **Sáu chỉ báo bằng luật:** tình trạng cấp đe doạ tính mạng, burden mạn nặng, giới hạn chăm sóc, hỗ trợ cơ quan, xét nghiệm bất thường nặng và tín hiệu cấp/hỗ trợ mới xuất hiện. Đây là heuristic từ hồ sơ đã có, không phải chẩn đoán được thẩm định độc lập. Hard-negative candidate được xác định khi có giới hạn chăm sóc, hoặc đồng thời có tín hiệu cấp và xét nghiệm bất thường nặng ở cửa sổ cuối. Ranking chỉ sử dụng candidate có nhãn quan sát và âm tại horizon tương ứng; sampler chỉ chọn candidate âm ở cả năm horizon làm nhánh negative khi ghép batch. Cờ candidate không được đưa trực tiếp vào predictor.

Thời điểm khả dụng của mỗi sự kiện là `max(thời gian lâm sàng, thời gian nhập/sửa nếu có, thời gian vào ICU sở hữu bản ghi)`, sau khi quy về đồng hồ bệnh viện. Chỉ đưa sự kiện khả dụng **trước** cuối cửa sổ vào đầu vào. Các trạng thái xuất viện, kết quả APACHE, `activeupondischarge`, trạng thái huỷ/dừng thuốc và kết quả vi sinh không rõ thời điểm khả dụng bị loại khỏi predictor. Thuốc biểu diễn **y lệnh**, không khẳng định đã dùng hoặc còn đang dùng; diagnosis/history biểu diễn thông tin đã được ghi nhận.

Manifest ghi nhận đã kiểm tra mọi mẫu, với **0 chồng lặp người bệnh, 0 chồng lặp bệnh viện, 0 giá trị đầu ra không hữu hạn và 0 vi phạm thời gian provenance**. Có 2,159 mẫu không có xét nghiệm ở bất kỳ cửa sổ nào (0.64%), 492 mẫu không có pseudo-note (0.15%), và 178,343 mẫu không có xét nghiệm ở cửa sổ cuối (52.63%); missingness được bảo toàn bằng mask.

### 2.4. Đặc điểm cohort, kết cục và đơn vị thống kê

Các bảng bổ sung dưới đây được tính bằng cách đọc **toàn bộ 338,861 bản ghi JSONL**, không lấy mẫu. Nhân khẩu học và kết cục trong bảng này tính **mỗi đợt nằm viện một lần**; một người tái nhập viện có thể xuất hiện ở nhiều đợt. Những thống kê gắn với landmark/horizon tính theo mẫu. Dấu ngoặc vuông là **[Q1–Q3]**; quantile dùng nội suy tuyến tính.


| Đặc điểm | Toàn cohort | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Số ICU stays nguồn thuộc cohort đã giữ | 165,355 | 117,238 | 17,030 | 31,087 |
| Tuổi, median [Q1–Q3] | 65.0 [53.0–76.0] | 65.0 [53.0–77.0] | 65.0 [52.0–77.0] | 65.0 [53.0–76.0] |
| Tuổi, mean ± SD | 63.3 ± 17.0 | 63.4 ± 17.1 | 63.2 ± 17.3 | 63.1 ± 16.8 |
| Tuổi được mã hoá thành 90 | 5,168 (3.77%) | 3,670 (3.82%) | 557 (4.06%) | 941 (3.43%) |
| Nam | 73,378 (53.51%) | 51,368 (53.51%) | 7,194 (52.43%) | 14,816 (54.02%) |
| Nữ | 63,733 (46.47%) | 44,601 (46.46%) | 6,527 (47.57%) | 12,605 (45.96%) |
| Không rõ giới tính | 29 (0.02%) | 22 (0.02%) | 1 (0.01%) | 6 (0.02%) |
| WHITE | 105,202 (76.71%) | 71,011 (73.98%) | 11,446 (83.41%) | 22,745 (82.93%) |
| BLACK | 15,578 (11.36%) | 11,767 (12.26%) | 1,181 (8.61%) | 2,630 (9.59%) |
| ASIAN | 2,304 (1.68%) | 1,758 (1.83%) | 126 (0.92%) | 420 (1.53%) |
| HISPANIC | 5,131 (3.74%) | 4,360 (4.54%) | 331 (2.41%) | 440 (1.60%) |
| OTHER / không rõ | 8,925 (6.51%) | 7,095 (7.39%) | 638 (4.65%) | 1,192 (4.35%) |
| Kết cục hospital Expired | 9,765 (7.12%) | 6,704 (6.98%) | 1,000 (7.29%) | 2,061 (7.51%) |
| Kết cục hospital Alive | 127,375 (92.88%) | 89,287 (93.02%) | 12,722 (92.71%) | 25,366 (92.49%) |
| Hospital LOS, ngày, median [Q1–Q3] | 5.57 [3.19–9.55] | 5.56 [3.20–9.50] | 5.50 [3.14–9.33] | 5.63 [3.18–9.77] |
| ICU LOS mỗi ICU stay nguồn, ngày, median [Q1–Q3] | 1.73 [0.93–3.12] | 1.69 [0.91–3.05] | 1.79 [0.90–3.27] | 1.85 [1.04–3.36] |
| Từ hospital admission đến ICU đầu tiên, giờ, median [Q1–Q3] | 3.80 [1.17–10.05] | 3.93 [1.27–10.48] | 2.88 [1.10–7.68] | 3.97 [0.78–9.62] |
| Đợt có ≥2 ICU stays | 22,960 (16.74%) | 17,306 (18.03%) | 2,700 (19.68%) | 2,954 (10.77%) |
| Người có ≥2 đợt nằm viện được giữ | 12,579 (10.49%) | 8,826 (10.53%) | 1,289 (10.81%) | 2,464 (10.21%) |


`Expired` ở đây là kết cục cuối cùng của đợt nằm viện, có thể xảy ra **sau 72 giờ kể từ landmark**; không đồng nhất với số mẫu dương ở horizon 72 giờ. Tuổi 90 bao gồm giá trị `>89` sau mã hoá và có thể cả tuổi 90 được ghi trực tiếp. ICU LOS dùng các ICU stays nguồn thuộc đợt đã chọn, kể cả ICU stay bắt đầu sau landmark cuối; đây là mô tả cohort, không phải đặc trưng được phép đưa vào dự báo. SD trong bảng là SD quần thể.

### 2.5. Landmark, lịch sử lặp lại và phân bố nhãn

Mỗi ô tỷ lệ trong bảng dưới dùng N của chính hàng đó. `Độ dài` là số cửa sổ 4 giờ, biểu diễn median [Q1–Q3]. `C` là cờ candidate trước nhãn; `S` là candidate âm ở cả năm horizon, định nghĩa đầy đủ ở mục 2.6.


| Partition | Landmark | N | Ngoài ICU | Độ dài | Candidate C | Stable HN S |
|---|---:|---:|---:|---:|---:|---:|
| Toàn cohort | 24h | 137,140 | 26,988 (19.68%) | 7.0 [7.0–9.0] | 14,034 (10.23%) | 12,086 (8.81%) |
| Toàn cohort | 48h | 119,132 | 53,356 (44.79%) | 13.0 [13.0–15.0] | 3,402 (2.86%) | 2,662 (2.23%) |
| Toàn cohort | 96h | 82,589 | 52,349 (63.38%) | 26.0 [25.0–28.0] | 1,512 (1.83%) | 1,116 (1.35%) |
| Train | 24h | 95,991 | 19,454 (20.27%) | 7.0 [7.0–9.0] | 9,597 (10.00%) | 8,248 (8.59%) |
| Train | 48h | 83,403 | 37,972 (45.53%) | 14.0 [13.0–15.0] | 2,348 (2.82%) | 1,848 (2.22%) |
| Train | 96h | 57,695 | 36,848 (63.87%) | 26.0 [25.0–28.0] | 1,062 (1.84%) | 791 (1.37%) |
| Validation | 24h | 13,722 | 2,303 (16.78%) | 7.0 [7.0–8.0] | 1,605 (11.70%) | 1,412 (10.29%) |
| Validation | 48h | 11,932 | 4,745 (39.77%) | 13.0 [13.0–15.0] | 366 (3.07%) | 300 (2.51%) |
| Validation | 96h | 8,269 | 4,972 (60.13%) | 25.0 [25.0–27.0] | 167 (2.02%) | 123 (1.49%) |
| Test | 24h | 27,427 | 5,231 (19.07%) | 7.0 [7.0–9.0] | 2,832 (10.33%) | 2,426 (8.85%) |
| Test | 48h | 23,797 | 10,639 (44.71%) | 14.0 [13.0–15.0] | 688 (2.89%) | 514 (2.16%) |
| Test | 96h | 16,625 | 10,529 (63.33%) | 26.0 [25.0–28.0] | 283 (1.70%) | 202 (1.22%) |


Số landmark được giữ trên mỗi đợt nằm viện và số mẫu trên mỗi người:


| Partition | 1 landmark/đợt | 2 landmark/đợt | 3 landmark/đợt | Mẫu/người, median [Q1–Q3] |
|---|---:|---:|---:|---:|
| Toàn cohort | 18,008 (13.13%) | 36,543 (26.65%) | 82,589 (60.22%) | 3.0 [2.0–3.0] |
| Train | 12,588 (13.11%) | 25,708 (26.78%) | 57,695 (60.10%) | 3.0 [2.0–3.0] |
| Validation | 1,790 (13.04%) | 3,663 (26.69%) | 8,269 (60.26%) | 3.0 [2.0–3.0] |
| Test | 3,630 (13.24%) | 7,172 (26.15%) | 16,625 (60.62%) | 3.0 [2.0–3.0] |


Prevalence theo landmark; mỗi ô là số dương (tỷ lệ trong N của hàng), không phải số tử vong độc lập:


| Partition | Landmark | N | 6h | 12h | 24h | 48h | 72h |
|---|---:|---:|---:|---:|---:|---:|---:|
| Toàn cohort | 24h | 137,140 | 491 (0.36%) | 950 (0.69%) | 1,780 (1.30%) | 3,050 (2.22%) | 4,092 (2.98%) |
| Toàn cohort | 48h | 119,132 | 322 (0.27%) | 631 (0.53%) | 1,229 (1.03%) | 2,271 (1.91%) | 3,133 (2.63%) |
| Toàn cohort | 96h | 82,589 | 215 (0.26%) | 406 (0.49%) | 830 (1.00%) | 1,501 (1.82%) | 2,025 (2.45%) |
| Test | 24h | 27,427 | 99 (0.36%) | 192 (0.70%) | 360 (1.31%) | 623 (2.27%) | 839 (3.06%) |
| Test | 48h | 23,797 | 79 (0.33%) | 148 (0.62%) | 257 (1.08%) | 473 (1.99%) | 646 (2.71%) |
| Test | 96h | 16,625 | 39 (0.23%) | 85 (0.51%) | 166 (1.00%) | 317 (1.91%) | 424 (2.55%) |


Phân bố toàn bộ chuỗi nhãn tích luỹ, thứ tự **[6h, 12h, 24h, 48h, 72h]**:


| Chuỗi nhãn | Toàn cohort | Train | Validation | Test |
|---|---:|---:|---:|---:|
| 00000 | 329,611 (97.27%) | 230,687 (97.30%) | 32,984 (97.23%) | 65,940 (97.19%) |
| 00001 | 2,428 (0.72%) | 1,677 (0.71%) | 255 (0.75%) | 496 (0.73%) |
| 00011 | 2,983 (0.88%) | 2,043 (0.86%) | 310 (0.91%) | 630 (0.93%) |
| 00111 | 1,852 (0.55%) | 1,308 (0.55%) | 186 (0.55%) | 358 (0.53%) |
| 01111 | 959 (0.28%) | 654 (0.28%) | 97 (0.29%) | 208 (0.31%) |
| 11111 | 1,028 (0.30%) | 720 (0.30%) | 91 (0.27%) | 217 (0.32%) |


`00000` gồm người xuất viện sống và những mẫu có tử vong xảy ra sau horizon 72 giờ. Một đợt tử vong có thể đóng góp các chuỗi nhãn khác nhau ở nhiều landmark. Tỷ lệ thay đổi giữa landmark mô tả các risk set khác nhau do người bệnh đã kết thúc nằm viện/tử vong bị loại ở landmark muộn.

### 2.6. Hard negatives: định nghĩa và thống kê đầy đủ

#### Phân biệt ba tập hợp

Trong builder eICU, cờ candidate **không dùng nhãn tương lai**. Đặt `A` = có tình trạng cấp đe doạ tính mạng được ghi nhận, `L` = có xét nghiệm bất thường nặng ở cửa sổ cuối, `R` = có giới hạn chăm sóc được ghi nhận. Khi đó:

```text
C_i   = R_i OR (A_i AND L_i)
HN_ik = C_i AND (m_ik = 1) AND (y_ik = 0)
S_i   = C_i AND không có nhãn dương ở bất kỳ horizon nào
      = C_i AND (y_i,72h = 0), vì cả năm mask đều bằng 1 và nhãn tích luỹ
```

`C` là candidate trước khi đối chiếu kết cục; `HN_k` là hard negative hợp lệ theo horizon trong điều kiện của ranking loss; `S` là tập negative mà **sampler chọn để ghép cặp**. Code sampler loại toàn bộ candidate có ít nhất một nhãn dương khỏi nhánh negative. Trong khi đó, loss xét `C` và nhãn âm riêng từng horizon, nên một candidate âm ở 6h nhưng dương ở 72h vẫn có thể là negative ở 6h khi cùng xuất hiện trong batch với positive 6h khác. Không gọi toàn bộ `C` là hard negative đã xác nhận.

Sáu slot lưu dưới tên kế thừa từ bài toán stroke nhưng đã được builder ánh xạ sang ý nghĩa mortality. Các tần suất dưới đây tính tại **cửa sổ cuối của mỗi mẫu**, không cộng các slot vì chúng có thể chồng lặp:


| Slot lưu trong JSONL | Ý nghĩa trong mortality | Toàn cohort | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|
| `target_icd_family` | A: tình trạng cấp đe doạ tính mạng | 82,109 (24.23%) | 58,385 (24.63%) | 8,030 (23.67%) | 15,694 (23.13%) |
| `prior_or_sequelae_icd` | Burden mạn nặng | 158,314 (46.72%) | 109,494 (46.18%) | 15,263 (44.99%) | 33,557 (49.46%) |
| `traumatic_intracranial_hemorrhage` | R: giới hạn chăm sóc | 15,857 (4.68%) | 10,787 (4.55%) | 1,880 (5.54%) | 3,190 (4.70%) |
| `note_target_mention` | Hỗ trợ cơ quan | 85,032 (25.09%) | 58,791 (24.80%) | 8,387 (24.72%) | 17,854 (26.31%) |
| `note_ruleout_language` | L: xét nghiệm bất thường nặng | 7,315 (2.16%) | 5,203 (2.19%) | 689 (2.03%) | 1,423 (2.10%) |
| `focal_neuro_symptom` | Tín hiệu cấp/hỗ trợ mới xuất hiện | 4,201 (1.24%) | 2,896 (1.22%) | 419 (1.24%) | 886 (1.31%) |


`A`, hỗ trợ cơ quan và giới hạn chăm sóc được nhận diện trong **24 giờ ngữ cảnh** đã khả dụng trước cuối cửa sổ, chỉ từ diagnosis/admission diagnosis/treatment/care plan/physical exam/medication. Past history và các mục family/social history không được dùng như tình trạng cấp. Burden mạn dùng diagnosis/admission diagnosis/past history đã biết. Tín hiệu mới là `A` hoặc hỗ trợ chuyển từ không có sang có so với cửa sổ trước; tại đầu lịch sử bị cắt, builder vẫn xét ngữ cảnh trước đó để tránh tạo tín hiệu mới giả.

Ví dụ nhóm từ khoá: `A` gồm arrest, shock, respiratory failure, sepsis/septic, cardiogenic, anoxic và code blue; hỗ trợ gồm ventilation/intubation, vasopressor/inotrope, dialysis/CRRT, ECMO và một số thuốc hỗ trợ; `R` gồm DNR/DNI, do-not-resuscitate/intubate, comfort care/measures, withdrawal of care/support và hospice. Builder chỉ loại phủ định rõ ở đầu mệnh đề, không thực hiện thẩm định lâm sàng hay xử lý phủ định đầy đủ. Care-limitation là một tín hiệu được phép dùng trước index và đồng thời là một nhánh chọn candidate; số liệu vì thế phụ thuộc cách ghi nhận chăm sóc tại từng cơ sở.

`L` dùng **giá trị xét nghiệm quan sát trong cửa sổ cuối**, không carry-forward từ cửa sổ trước. Các ngưỡng là luật xây dựng đặc trưng của thí nghiệm, không phải bộ tiêu chuẩn chẩn đoán được xác thực:


| Xét nghiệm | Điều kiện tạo L |
|---|---:|
| Lactate | ≥4 mmol/L |
| pH | <7.2 hoặc >7.6 |
| Potassium | <2.5 hoặc ≥6 mmol/L |
| Sodium | <120 hoặc >160 mmol/L |
| Hemoglobin | <7 g/dL |
| Platelets | <50 K/mcL |
| Creatinine | ≥4 mg/dL |
| Total bilirubin | ≥5 mg/dL |
| Glucose | <40 hoặc ≥600 mg/dL |


#### Quy mô candidate, hard negative và mức làm giàu nguy cơ


| Partition | N | Candidate C / N | Stable HN S / N | Dương 72h / C | Dương 72h / ngoài C | Tỷ số prevalence C/ngoài C |
|---|---:|---:|---:|---:|---:|---:|
| Toàn cohort | 338,861 | 18,948 (5.59%) | 15,864 (4.68%) | 3,084 (16.28%) | 6,166 (1.93%) | 8.44× |
| Train | 237,089 | 13,007 (5.49%) | 10,887 (4.59%) | 2,120 (16.30%) | 4,282 (1.91%) | 8.53× |
| Validation | 33,923 | 2,138 (6.30%) | 1,835 (5.41%) | 303 (14.17%) | 636 (2.00%) | 7.08× |
| Test | 67,849 | 3,803 (5.61%) | 3,142 (4.63%) | 661 (17.38%) | 1,248 (1.95%) | 8.92× |


Cột `Dương 72h / C` và `Dương 72h / ngoài C` có mẫu số khác nhau và dùng để mô tả mức làm giàu nguy cơ của luật. Đây là tỷ số prevalence mô tả ở cấp mẫu, không phải ước lượng nhân quả hoặc ước lượng đã điều chỉnh theo người/bệnh viện. `S` chỉ âm trong các horizon đang xét; không đồng nghĩa xuất viện sống hay không thể tử vong muộn hơn.

Các nhánh tạo candidate bên dưới **loại trừ lẫn nhau**, nên cộng đúng bằng số `C`:


| Nhánh tạo C | Toàn cohort | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Chỉ R, không đồng thời A∧L | 15,449 (81.53%) | 10,493 (80.67%) | 1,844 (86.25%) | 3,112 (81.83%) |
| A∧L, không R | 3,091 (16.31%) | 2,220 (17.07%) | 258 (12.07%) | 613 (16.12%) |
| Cả R và A∧L | 408 (2.15%) | 294 (2.26%) | 36 (1.68%) | 78 (2.05%) |

Tổng cộng **15,857/18,948 candidate (83.69%)** có tín hiệu giới hạn chăm sóc `R`, tính cả nhánh chồng lặp. Có **14,034 candidate (74.07%)** nằm ở landmark 24h. Vì vậy, pool này tập trung mạnh vào tín hiệu giới hạn chăm sóc và landmark đầu tiên. Việc candidate giảm ở landmark muộn còn chịu ảnh hưởng của cửa sổ ghi nhận 24h và yêu cầu xét nghiệm mới trong 4h cuối; không diễn giải trực tiếp thành tình trạng lâm sàng đã cải thiện hay giới hạn chăm sóc đã được huỷ.


Hard negatives theo horizon trên **toàn cohort**; `HN âm sớm, dương muộn` là phần HN ở horizon hiện tại nhưng có tử vong trong horizon 72h:


| Horizon | Positive | Negative | HN_k | HN_k / Negative | Stable HN S | HN âm sớm, dương muộn |
|---|---:|---:|---:|---:|---:|---:|
| 6h | 1,028 | 337,833 | 18,411 | 5.45% | 15,864 | 2,547 |
| 12h | 1,987 | 336,874 | 17,960 | 5.33% | 15,864 | 2,096 |
| 24h | 3,839 | 335,022 | 17,285 | 5.16% | 15,864 | 1,421 |
| 48h | 6,822 | 332,039 | 16,434 | 4.95% | 15,864 | 570 |
| 72h | 9,250 | 329,611 | 15,864 | 4.81% | 15,864 | 0 |


Phân bố HN theo split; mỗi ô là **số HN_k (phần trăm trong các mẫu âm ở horizon đó của split)**:


| Horizon | Train | Validation | Test |
|---|---:|---:|---:|
| 6h | 12,639 (5.35%) | 2,084 (6.16%) | 3,688 (5.45%) |
| 12h | 12,333 (5.23%) | 2,033 (6.03%) | 3,594 (5.33%) |
| 24h | 11,861 (5.06%) | 1,973 (5.88%) | 3,451 (5.15%) |
| 48h | 11,276 (4.85%) | 1,893 (5.70%) | 3,265 (4.91%) |
| 72h | 10,887 (4.72%) | 1,835 (5.56%) | 3,142 (4.76%) |


Riêng test, HN theo từng landmark; mẫu số vẫn là số âm trong landmark/horizon tương ứng:


| Landmark | 6h | 12h | 24h | 48h | 72h |
|---|---:|---:|---:|---:|---:|
| 24h | 2,762 (10.11%) | 2,708 (9.94%) | 2,622 (9.69%) | 2,507 (9.35%) | 2,426 (9.12%) |
| 48h | 661 (2.79%) | 632 (2.67%) | 592 (2.51%) | 539 (2.31%) | 514 (2.22%) |
| 96h | 265 (1.60%) | 254 (1.54%) | 237 (1.44%) | 219 (1.34%) | 202 (1.25%) |


#### Các tag khác và hoạt động thực tế của sampler

`prior_related_event` và `high_chronic_risk_burden` là hai tag trùng ý nghĩa trong builder này. `target_symptom_or_lab_signal` là `A OR L`, rộng hơn nhánh candidate `A AND L`. `cardiovascular_burden` và `renal_burden` dùng từ khoá trên lịch sử đã biết, không tự động đưa mẫu vào candidate. `prior_target_event` và `target_ruleout_language` luôn false trong builder mortality. Không gộp tất cả tag thành một luật HN mới.


| Tag / ý nghĩa | Toàn cohort | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Burden mạn; cũng là high_chronic_risk_burden | 158,314 (46.72%) | 109,494 (46.18%) | 15,263 (44.99%) | 33,557 (49.46%) |
| A OR L | 85,925 (25.36%) | 61,074 (25.76%) | 8,425 (24.84%) | 16,426 (24.21%) |
| Burden tim mạch | 144,894 (42.76%) | 101,085 (42.64%) | 13,352 (39.36%) | 30,457 (44.89%) |
| Burden thận | 51,923 (15.32%) | 35,235 (14.86%) | 4,748 (14.00%) | 11,940 (17.60%) |


Log full HACED ghi **6,402 mẫu train có ít nhất một nhãn dương**, và cả 6,402 đều được ghép với một negative khác thuộc `S` trong kế hoạch sampler. Sampler chọn horizon dương sớm nhất của anchor. Phân bổ cặp theo horizon là:


| Horizon ghép cặp | Số positive anchors được ghép |
|---|---:|
| 6h | 720 |
| 12h | 654 |
| 24h | 1,308 |
| 48h | 2,043 |
| 72h | 1,677 |


Có 237,089 mẫu và 59,273 minibatch/epoch, batch size 4; không oversample hay thêm bản sao. 6,402 cặp tương ứng 12,804 lượt mẫu thuộc cặp; 224,285 mẫu còn lại vẫn được dùng trong epoch. Ranking loss xét mọi tổ hợp positive–HN hợp lệ trong batch và lấy trung bình theo horizon có cặp, không chỉ đúng cặp sampler đã tạo. Việc ghép ở cấp mẫu; sampler hiện không áp ràng buộc hai thành viên phải khác người bệnh, đợt nằm viện, landmark hoặc bệnh viện. Validation/test không dùng sampler ghép cặp.

Trong history full HACED, số batch có **ranking hinge loss >0** ở epoch 1/6/11 lần lượt là **4,759 / 4,241 / 4,127**. Đây không phải số cặp hợp lệ: một batch có thể có nhiều cặp, và cặp đã thoả margin có loss bằng 0. Các cặp không được lưu thành danh sách, nên không suy ra thêm số người hay số bệnh viện khác nhau trong cặp từ log tổng hợp.

### 2.7. Độ phủ modality, missingness và giới hạn độ dài

Mẫu số `cửa sổ` trong các bảng này là **sample-window đã phát sinh**: cửa sổ cùng một đợt nằm viện có thể được tính lại ở nhiều landmark. Không diễn giải thành số thời điểm/xét nghiệm nguồn duy nhất.


| Đặc điểm | Toàn cohort | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Tổng sample-windows | 5,897,064 | 4,155,472 | 572,976 | 1,168,616 |
| Số bước lịch sử, mean ± SD | 17.40 ± 11.06 | 17.53 ± 11.13 | 16.89 ± 10.76 | 17.22 ± 10.94 |
| Số bước lịch sử, median [Q1–Q3] | 13.0 [8.0–25.0] | 13.0 [8.0–25.0] | 13.0 [8.0–25.0] | 13.0 [8.0–25.0] |
| Số bước lịch sử, min–max | 6–50 | 6–50 | 6–50 | 6–50 |
| Mẫu có đúng 50 cửa sổ | 12,619 (3.72%) | 9,095 (3.84%) | 1,130 (3.33%) | 2,394 (3.53%) |
| Mẫu thực sự bị cắt lịch sử >50 cửa sổ | 12,029 (3.55%) | 8,658 (3.65%) | 1,075 (3.17%) | 2,296 (3.38%) |
| Mẫu không có xét nghiệm trong toàn lịch sử | 2,159 (0.64%) | 1,636 (0.69%) | 66 (0.19%) | 457 (0.67%) |
| Mẫu không có pseudo-note trong toàn lịch sử | 492 (0.15%) | 332 (0.14%) | 58 (0.17%) | 102 (0.15%) |
| Mẫu không có xét nghiệm ở cửa sổ cuối | 178,343 (52.63%) | 127,498 (53.78%) | 17,346 (51.13%) | 33,499 (49.37%) |
| Mẫu không có pseudo-note ở cửa sổ cuối | 1,120 (0.33%) | 685 (0.29%) | 237 (0.70%) | 198 (0.29%) |
| Mẫu không có mã/khái niệm ở cửa sổ cuối | 2,917 (0.86%) | 1,733 (0.73%) | 599 (1.77%) | 585 (0.86%) |
| Cửa sổ không có xét nghiệm | 3,461,582 (58.70%) | 2,482,233 (59.73%) | 322,854 (56.35%) | 656,495 (56.18%) |
| Cửa sổ không có pseudo-note | 1,676,770 (28.43%) | 1,202,928 (28.95%) | 151,634 (26.46%) | 322,208 (27.57%) |
| Cửa sổ đồng thời có xét nghiệm và pseudo-note | 2,429,740 (41.20%) | 1,669,561 (40.18%) | 249,023 (43.46%) | 511,156 (43.74%) |
| Ký tự pseudo-note/cửa sổ, median [Q1–Q3] | 1068 [0–1960] | 1046 [0–1961] | 1023 [0–1953] | 1170 [0–1961] |
| Ký tự pseudo-note/cửa sổ, mean | 1051.1 | 1042.8 | 1043.5 | 1084.6 |
| Dòng concept/pseudo-note/cửa sổ, median [Q1–Q3] | 12 [0–22] | 12 [0–22] | 12 [0–22] | 13 [0–22] |


Tỷ lệ đúng 50 bước và tỷ lệ thực sự bị cắt khác nhau: mẫu vốn có đúng 50 bước không bị cắt. Các thống kê độ dài pseudo-note tính trên mọi cửa sổ, gồm chuỗi rỗng; đây là độ dài **trước tokenizer**. Không suy ra tỷ lệ token bị cắt ở ngân sách 256 token từ số ký tự.

#### Xét nghiệm: đơn vị, khoảng chấp nhận và độ phủ

`Có trong lịch sử` là tỷ lệ mẫu có ít nhất một quan sát của biến đó; `có ở bước cuối` dùng N mẫu; `có ở cửa sổ` dùng tổng sample-windows. Các khoảng dưới đây chỉ là bộ lọc plausibility của builder. Mỗi cửa sổ có tối đa một giá trị cho mỗi biến.


| Biến | Đơn vị | Khoảng chấp nhận | Có trong lịch sử | Có ở bước cuối | Có ở cửa sổ |
|---|---:|---:|---:|---:|---:|
| creatinine | mg/dL | 0.1–25 | 333,038 (98.28%) | 38,795 (11.45%) | 1,035,889 (17.57%) |
| blood_urea_nitrogen | mg/dL | 1–250 | 332,952 (98.26%) | 38,556 (11.38%) | 1,032,783 (17.51%) |
| sodium | mmol/L | 90–190 | 333,275 (98.35%) | 42,130 (12.43%) | 1,083,694 (18.38%) |
| potassium | mmol/L | 1–12 | 332,867 (98.23%) | 47,935 (14.15%) | 1,155,764 (19.60%) |
| chloride | mmol/L | 50–160 | 331,969 (97.97%) | 39,033 (11.52%) | 1,039,995 (17.64%) |
| bicarbonate | mmol/L | 3–60 | 323,001 (95.32%) | 45,005 (13.28%) | 1,129,537 (19.15%) |
| anion_gap | mmol/L | -10–60 | 265,391 (78.32%) | 30,994 (9.15%) | 822,367 (13.95%) |
| glucose | mg/dL | 10–1500 | 334,809 (98.80%) | 142,651 (42.10%) | 2,170,687 (36.81%) |
| white_blood_cells | K/mcL | 0.1–200 | 332,112 (98.01%) | 31,853 (9.40%) | 946,968 (16.06%) |
| hemoglobin | g/dL | 2–25 | 331,597 (97.86%) | 39,354 (11.61%) | 1,050,569 (17.82%) |
| platelet_count | K/mcL | 1–2000 | 328,107 (96.83%) | 32,160 (9.49%) | 946,525 (16.05%) |
| albumin | g/dL | 0.5–7 | 253,744 (74.88%) | 12,975 (3.83%) | 474,943 (8.05%) |
| total_bilirubin | mg/dL | 0.05–60 | 240,406 (70.95%) | 10,777 (3.18%) | 426,606 (7.23%) |
| lactate | mmol/L | 0.1–30 | 141,284 (41.69%) | 7,288 (2.15%) | 266,914 (4.53%) |
| ph | dimensionless | 6.5–7.9 | 160,788 (47.45%) | 12,895 (3.81%) | 371,961 (6.31%) |


Độ phủ xét nghiệm trong lịch sử theo split, mỗi ô dùng N mẫu của split:


| Biến | Train | Validation | Test |
|---|---:|---:|---:|
| creatinine | 232,893 (98.23%) | 33,676 (99.27%) | 66,469 (97.97%) |
| blood_urea_nitrogen | 232,854 (98.21%) | 33,654 (99.21%) | 66,444 (97.93%) |
| sodium | 233,052 (98.30%) | 33,667 (99.25%) | 66,556 (98.09%) |
| potassium | 232,706 (98.15%) | 33,671 (99.26%) | 66,490 (98.00%) |
| chloride | 231,990 (97.85%) | 33,662 (99.23%) | 66,317 (97.74%) |
| bicarbonate | 223,777 (94.39%) | 33,665 (99.24%) | 65,559 (96.62%) |
| anion_gap | 173,470 (73.17%) | 30,316 (89.37%) | 61,605 (90.80%) |
| glucose | 234,116 (98.75%) | 33,672 (99.26%) | 67,021 (98.78%) |
| white_blood_cells | 232,601 (98.11%) | 33,626 (99.12%) | 65,885 (97.11%) |
| hemoglobin | 232,162 (97.92%) | 33,643 (99.17%) | 65,792 (96.97%) |
| platelet_count | 228,729 (96.47%) | 33,624 (99.12%) | 65,754 (96.91%) |
| albumin | 176,811 (74.58%) | 27,458 (80.94%) | 49,475 (72.92%) |
| total_bilirubin | 165,501 (69.81%) | 26,756 (78.87%) | 48,149 (70.96%) |
| lactate | 100,256 (42.29%) | 17,013 (50.15%) | 24,015 (35.39%) |
| ph | 113,348 (47.81%) | 15,370 (45.31%) | 32,070 (47.27%) |


#### Vocabulary và OTHER


| Loại mã/khái niệm | Vocab train đầy đủ | Trong 256 mục đầu |
|---|---:|---:|
| 9 | 824 | 104 |
| 10 | 60 | 1 |
| A | 390 | 45 |
| D | 715 | 23 |
| H | 240 | 83 |


Prefix `9`/`10` là ICD-9/ICD-10; `A` là admission-diagnosis concept; `D` là diagnosis fallback theo text; `H` là past-history concept. Một số prefix có thể không xuất hiện. OTHER bao gồm cả mục đã có trong vocab train đầy đủ nhưng ngoài top 256 và mã/concept chưa có trong vocab train; không đồng nhất OTHER với mã chỉ xuất hiện ở test.


| Partition | Mã/concept tại bước cuối, median [Q1–Q3] | Mẫu kích hoạt OTHER ở bước cuối | Lượt mã/concept bước cuối ngoài vocab 2,229 mục |
|---|---:|---:|---:|
| Toàn cohort | 6.0 [4.0–9.0] | 206,762 (61.02%) | 251 |
| Train | 6.0 [4.0–9.0] | 143,108 (60.36%) | 0 |
| Validation | 6.0 [4.0–8.0] | 19,840 (58.49%) | 97 |
| Test | 7.0 [4.0–9.0] | 43,814 (64.58%) | 154 |


Cột cuối đếm lượt mã/concept trên sample cuối, nên cùng một concept có thể được tính lại ở nhiều landmark; không phải số concept duy nhất. Tần suất raw ICU event và tần suất sample-window là các mẫu số khác nhau.

### 2.8. Quy mô nguồn đặc trưng và sự chậm trễ ghi nhận

`Rows scanned` là số dòng nguồn được duyệt; `staged` là số dòng giữ lại sau lọc cohort, nội dung, khả dụng trước landmark cuối và kiểm tra giá trị/đơn vị. Không phải mọi dòng staged đều còn xuất hiện sau giới hạn 50 cửa sổ hoặc ngân sách pseudo-note. `Delayed entry` chỉ đếm khi bảng có trường nhập/sửa và thời gian đó muộn hơn thời gian lâm sàng; 0 ở các bảng thiếu trường này không chứng minh không có chậm ghi nhận ngoài thực tế.


| Nguồn | Rows scanned | Staged | Delayed entry / staged |
|---|---:|---:|---:|
| diagnosis | 2,710,672 | 1,425,291 | 0 (0.00%) |
| admissionDx | 626,858 | 140,771 | 0 (0.00%) |
| pastHistory | 1,149,180 | 582,582 | 570,572 (97.94%) |
| treatment | 3,688,745 | 2,009,580 | 0 (0.00%) |
| carePlanGeneral | 3,115,018 | 1,085,309 | 0 (0.00%) |
| physicalExam | 9,212,316 | 1,789,411 | 0 (0.00%) |
| medication | 7,301,853 | 3,168,581 | 0 (0.00%) |
| allergy | 251,949 | 167,136 | 165,659 (99.12%) |
| note | 2,254,179 | 330,758 | 328,646 (99.36%) |
| lab | 39,132,531 | 9,843,672 | 6,816,102 (69.24%) |


Các mục được giữ từ `note` chỉ thuộc các phần có cấu trúc về social history, family history, allergies, pre-admission medications và surgery, sau loại các mục giao diện không có nội dung. Với lab, builder dùng thời điểm revised nếu muộn hơn thời điểm lâm sàng; với medication, đây là **order-time**, không phải administration-time. Giữ thời điểm nhập/sửa giúp tránh đưa kết quả/codification vào lịch sử sớm hơn khi thực sự khả dụng.

### 2.9. Đặc điểm bệnh viện và độ bất định của proxy tử vong

Mỗi hàng dưới tính phân bố số mẫu **giữa các bệnh viện**, khác với pooled test metrics. Bệnh viện không có ca dương ở một horizon không có AUC hợp lệ riêng cho horizon đó, dù metric pooled vẫn tính được.


| Partition | Bệnh viện | Mẫu/bệnh viện, median [Q1–Q3] | Mẫu/bệnh viện, min–max | Bệnh viện 0 positive 6h | Bệnh viện 0 positive 72h |
|---|---:|---:|---:|---:|---:|
| Train | 149 | 838.0 [282.0–2074.0] | 5–11,765 | 34 | 13 |
| Validation | 18 | 1073.0 [492.8–2307.5] | 60–9,853 | 4 | 1 |
| Test | 40 | 916.5 [362.2–2177.0] | 16–8,702 | 5 | 4 |


Đối với đợt có ghi nhận ICU `Expired`, có thể so sánh thời điểm ICU discharge đó với hospital death proxy. Bảng sau tính một lần/đợt trên **nhóm có ICU Expired được ghi nhận**, không thay đổi nhãn hoặc death-time policy đã dùng:


| Partition | Đợt có ICU Expired | Hospital proxy − ICU Expired, giờ, median [Q1–Q3] | Gap >0 giờ | Gap >6 giờ | Gap >24 giờ |
|---|---:|---:|---:|---:|---:|
| Toàn cohort | 6,439 | 0.00 [0.00–1.28] | 2,268 (35.22%) | 87 (1.35%) | 7 (0.11%) |
| Train | 4,397 | 0.00 [0.00–0.97] | 1,499 (34.09%) | 60 (1.36%) | 4 (0.09%) |
| Validation | 679 | 0.00 [0.00–1.18] | 258 (38.00%) | 11 (1.62%) | 2 (0.29%) |
| Test | 1,363 | 0.00 [0.00–1.80] | 511 (37.49%) | 16 (1.17%) | 1 (0.07%) |


Gap mô tả mức lệch giữa hai trường ghi nhận, không xác định trường nào là thời điểm tử vong chính xác. Các mẫu vẫn dùng `hospital_discharge` như thí nghiệm đã chạy, đồng thời loại landmark sau ICU Expired đã biết. Không diễn giải bảng này như kết quả sensitivity analysis đã huấn luyện lại với một endpoint khác.


## 3. Cấu hình và giao thức đánh giá

HACED giữ hai stream chronic–acute; historical stream tắt. Structured encoder có một Transformer layer, bốn attention heads; hidden dimension 256, ICD embedding 64 và dropout 0.3. Encoder `yikuan8/Clinical-Longformer` được đóng băng. Mô hình có 150,317,131 tham số tổng, trong đó 1,657,675 được huấn luyện; rationale generation tắt.

Loss gồm weighted BCE, monotonic penalty, hard-negative ranking và gate prior với \(\lambda_{mono}=0.01\), \(\lambda_{rank}=0.05\), \(\lambda_{gate}=0.01\); ranking margin 0.02. Positive weights tính trên train, chặn tối đa 100, lần lượt là **[100, 100, 87.4001, 49.1776, 36.0336]**. Batch size 4, learning rate \(10^{-4}\), weight decay \(10^{-5}\), gradient clipping 1.0. Full HACED đặt tối đa 50 epoch, early-stopping patience 5; thực tế dừng sau 11 epoch. Sampler ghép positive–hard negative nhưng mỗi mẫu train chỉ xuất hiện một lần/epoch.

Gate prior chronic/acute giữ cùng thứ tự năm horizon như triển khai gốc, được áp vào các horizon theo giờ: **(0.2222, 0.7778), (0.2778, 0.7222), (0.4706, 0.5294), (0.6471, 0.3529), (0.7647, 0.2353)**. Các prior này không được ước lượng lại theo thời lượng 6–72 giờ.

Tất cả mô hình dùng cùng dataset, split bệnh viện, nhãn và thang thời gian giờ; các thống kê/vocab/biểu diễn riêng cho baseline được fit từ train. LSTM, HiTANet, ODE-GAT, GT-BEHRT, KEDGN và ETHOS không đọc pseudo-notes của người bệnh. CARER và TFT-BCE có đọc cùng nguồn pseudo-notes; CARER dùng patient-level text fusion, còn HACED dùng visit-level fusion. Vì vậy, đây là so sánh các triển khai trong repository với cách sử dụng modality riêng, không phải mọi mô hình đều có đầu vào văn bản giống hệt.

Checkpoint được chọn bằng **validation macro-AUPRC**, sau đó đánh giá test. Mỗi metric macro là trung bình không trọng số trên năm horizon, tính trên các mẫu của cả ba landmark gộp lại; không phải trung bình theo bệnh viện hoặc metric riêng từng landmark. `AUPRC` trong code là **average precision**. `R@10` là Recall@FPR10, tính bằng nội suy ROC trên tập đánh giá; không phải recall tại ngưỡng FPR10 đã chọn trên validation. F1, Precision và Recall dùng ngưỡng **0.5**; ECE dùng 15 bin độ rộng bằng nhau.

Chỉ có **một fixed split, một lần chạy/biến thể**, seed cấu hình 42. `std=0` trong `final_summary.json` là hệ quả chỉ có một fold; không báo cáo thành độ ổn định qua nhiều seed hay khoảng tin cậy. **Mục 6 bổ sung CI từ 2,000 paired patient-cluster và 2,000 paired hospital-cluster bootstrap trên các checkpoint cố định**, không phải biến thiên do huấn luyện nhiều seed.

## 4. So sánh HACED với baseline

Tất cả metric dưới đây trên thang 0–1. AUC/AUPRC/R@10/F1 càng cao càng tốt; Brier/ECE càng thấp càng tốt. Cột epoch là **số epoch đã chạy / epoch được chọn**, đánh số từ 1 theo `history_fold_1.csv`; ETHOS có thêm 20 epoch language-model pretraining ngoài số epoch supervised trong bảng. In đậm là tốt nhất trong từng cột metric.

| Mô hình | AUC ↑ | AUPRC ↑ | R@10 ↑ | F1 ↑ | Brier ↓ | ECE ↓ | Epoch chạy/chọn |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HACED** | **0.9020** | **0.2254** | **0.7277** | **0.2524** | 0.01338 | 0.01223 | 11 / 6 |
| CARER | 0.9007 | 0.1991 | 0.7079 | 0.2460 | 0.01364 | 0.00770 | 14 / 9 |
| KEDGN | 0.8768 | 0.1850 | 0.6571 | 0.1816 | 0.01280 | 0.00832 | 8 / 3 |
| TFT-BCE | 0.8730 | 0.1796 | 0.6960 | 0.1528 | 0.01330 | 0.00818 | 1 / 1 |
| ODE-GAT | 0.8759 | 0.1767 | 0.6460 | 0.0956 | **0.01247** | **0.00648** | 8 / 3 |
| LSTM | 0.8707 | 0.1735 | 0.6416 | 0.1446 | 0.06559 | 0.11942 | 13 / 8 |
| HiTANet | 0.8719 | 0.1682 | 0.6324 | 0.2234 | 0.02879 | 0.04919 | 12 / 7 |
| GT-BEHRT | 0.8535 | 0.1507 | 0.6008 | 0.2181 | 0.02103 | 0.04526 | 15 / 10 |
| ETHOS | 0.7992 | 0.0723 | 0.4752 | 0.1158 | 0.05815 | 0.11879 | 21 / 16 |

So với CARER, HACED tăng AUPRC **0.02623** (**13.17% tương đối**), R@10 **0.01976** (**2.79% tương đối**, tương đương 1.98 điểm phần trăm recall) và AUC **0.00130**. Lợi thế AUC nhỏ hơn rõ rệt lợi thế AUPRC. HACED có F1 cao nhất trong các run hiện có, nhưng **không dẫn đầu Brier/ECE**; ODE-GAT thấp nhất ở cả hai metric này. Các kết quả không đồng nghĩa với ưu thế calibration của HACED.

### AUPRC theo từng horizon

| Mô hình | 6 giờ | 12 giờ | 24 giờ | 48 giờ | 72 giờ |
|---|---:|---:|---:|---:|---:|
| **HACED** | **0.1194** | **0.1795** | **0.2327** | **0.2859** | **0.3094** |
| CARER | 0.1118 | 0.1408 | 0.2066 | 0.2552 | 0.2814 |
| KEDGN | 0.0952 | 0.1390 | 0.1903 | 0.2379 | 0.2627 |
| TFT-BCE | 0.0999 | 0.1309 | 0.1810 | 0.2288 | 0.2572 |
| ODE-GAT | 0.0977 | 0.1235 | 0.1785 | 0.2304 | 0.2536 |
| LSTM | 0.0923 | 0.1127 | 0.1795 | 0.2289 | 0.2538 |
| HiTANet | 0.0811 | 0.1065 | 0.1720 | 0.2271 | 0.2545 |
| GT-BEHRT | 0.0678 | 0.0995 | 0.1502 | 0.2061 | 0.2296 |
| ETHOS | 0.0287 | 0.0453 | 0.0684 | 0.0986 | 0.1202 |

HACED dẫn đầu AUPRC ở cả năm horizon. Các AUPRC giữa những horizon có prevalence khác nhau không trực tiếp biểu thị bài toán nào dễ hơn. AUC và R@10 chi tiết của HACED so với CARER:

| Horizon | AUC HACED | AUC CARER | R@10 HACED | R@10 CARER |
|---|---:|---:|---:|---:|
| 6 giờ | 0.9162 | 0.9083 | 0.7788 | 0.7512 |
| 12 giờ | 0.9190 | 0.9150 | 0.7741 | 0.7506 |
| 24 giờ | 0.9037 | 0.9049 | 0.7254 | 0.7203 |
| 48 giờ | 0.8897 | 0.8933 | 0.6943 | 0.6759 |
| 72 giờ | 0.8815 | 0.8822 | 0.6658 | 0.6417 |

HACED dẫn đầu R@10 ở cả năm horizon trong toàn bộ các baseline; CARER có AUC cao hơn HACED ở 24, 48 và 72 giờ. Vì vậy, ưu thế không đồng đều trên mọi metric tại từng horizon.

## 5. Ablation study đã lưu

Các biến thể lần lượt bỏ monotonic penalty, bỏ ranking loss, bỏ gate prior và tắt acute stream. Biến thể bỏ ranking vẫn giữ sampler ghép cặp để chỉ thay đổi trọng số ranking loss trong cấu hình. Historical stream luôn tắt. \(\Delta\)AUPRC là ablation trừ full HACED.

| Biến thể | AUC ↑ | AUPRC ↑ | R@10 ↑ | F1 ↑ | ΔAUPRC | Epoch chạy/chọn |
|---|---:|---:|---:|---:|---:|---:|
| Full HACED | 0.9020 | 0.2254 | 0.7277 | 0.2524 | — | 11 / 6 |
| w/o monotonic | 0.8935 | 0.1902 | 0.6976 | 0.1814 | −0.0352 | 1 / 1 |
| w/o hard-negative rank | 0.8796 | 0.1803 | 0.6865 | 0.1683 | −0.0451 | 1 / 1 |
| w/o gate prior | 0.8799 | 0.1846 | 0.6824 | 0.1855 | −0.0408 | 1 / 1 |
| chronic-only | 0.8858 | 0.1922 | 0.6900 | 0.1386 | −0.0332 | 1 / 1 |

Tất cả ablation có AUPRC/AUC/R@10 thấp hơn full model trong các run hiện có. Mức giảm AUPRC lần lượt là 15.61%, 20.02%, 18.08% và 14.72% tương đối với full HACED. Tuy nhiên, **ngân sách 1 epoch so với checkpoint full ở epoch 6 là yếu tố gây nhiễu**: chưa thể quy toàn bộ mức giảm cho thành phần bị bỏ, hoặc kết luận ranking là thành phần quan trọng nhất chỉ từ thứ tự mức giảm này. `history` của full model chỉ lưu validation metrics từng epoch; không có kết quả test của full HACED tại epoch 1 để tạo đối chiếu cùng số epoch từ các artifact hiện có.

### Kiểm tra monotonicity từ dự đoán test đã lưu

Dùng cùng định nghĩa của supplement: `PairVRε` là tỷ lệ cặp horizon kề nhau có \(p_k-p_{k+1}>\epsilon\), và `AnyVRε` là tỷ lệ mẫu có ít nhất một cặp vi phạm. Có **271,396 cặp hợp lệ** (67,849 × 4); các giá trị trong bảng là **phần trăm**, càng thấp càng tốt. Đây là phép tính bổ sung trên CSV dự đoán, không phải một lần chạy huấn luyện mới.

| Biến thể | PairVR₀ (%) | PairVR₁₀⁻³ (%) | AnyVR₁₀⁻³ (%) |
|---|---:|---:|---:|
| Full HACED | 0.01695 | 0.01363 | 0.05453 |
| w/o monotonic | 0.03832 | 0.01363 | 0.05453 |
| w/o hard-negative rank | 0.00000 | 0.00000 | 0.00000 |
| w/o gate prior | 0.00000 | 0.00000 | 0.00000 |
| chronic-only | 0.00000 | 0.00000 | 0.00000 |

Full HACED có 46 cặp đảo thứ tự so với 104 cặp ở w/o monotonic khi \(\epsilon=0\). Nhưng ở \(\epsilon=10^{-3}\), **hai mô hình cùng có 37 cặp vi phạm trên 37 mẫu**. Dữ liệu này không cho thấy cải thiện ở tolerance \(10^{-3}\), và vẫn chịu giới hạn ngân sách huấn luyện nêu trên.

Mean gate chronic của HACED theo năm horizon là **[0.2280, 0.2805, 0.4667, 0.6422, 0.7590]**; acute là **[0.7720, 0.7195, 0.5333, 0.3578, 0.2410]**; historical bằng 0. Routing chuyển dần từ acute sang chronic và gần với prior đã áp. Đây là mô tả hành vi của gate có regularization, chưa đủ để kết luận các stream đã được xác thực về ý nghĩa lâm sàng.

### Phân tích ranking và false alerts trong tập hard-negative test

Phần này tính thêm từ CSV test đã lưu của full HACED và w/o hard-negative ranking; không huấn luyện lại. Dùng `HN_k=C∧y_k=0`, cùng quy mô của mục 2.6. `PairAcc` là tỷ lệ **mọi cặp** positive–HN tại cùng horizon có `p_positive > p_HN`; tie không tính là thành công. HN-FPR dùng ngưỡng cố định **0.5**, khác giao thức ngưỡng chọn trên validation để nhắm FPR10 trong supplement. Không có dự đoán validation từng mẫu được lưu trong bộ artifact hiện tại để tính lại giao thức ngưỡng đó.


| Horizon | Positive | HN_k | PairAcc HACED | PairAcc w/o rank | HN-FP HACED @0.5 | HN-FP w/o rank @0.5 | FPR toàn bộ âm HACED @0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6h | 217 | 3,688 | 0.7029 | 0.6564 | 130 (3.52%) | 47 (1.27%) | 0.240% |
| 12h | 425 | 3,594 | 0.6995 | 0.6582 | 177 (4.92%) | 75 (2.09%) | 0.350% |
| 24h | 783 | 3,451 | 0.6740 | 0.6474 | 178 (5.16%) | 98 (2.84%) | 0.361% |
| 48h | 1,413 | 3,265 | 0.6584 | 0.6228 | 151 (4.62%) | 87 (2.66%) | 0.328% |
| 72h | 1,909 | 3,142 | 0.6470 | 0.6059 | 141 (4.49%) | 85 (2.71%) | 0.323% |


Full HACED có PairAcc trên HN cao hơn ở cả năm horizon trong các run hiện có. HN-FPR tại ngưỡng 0.5 của full model lại cao hơn w/o ranking ở cả năm horizon; không kết luận rằng ranking đã giảm false alerts từ bảng này. So sánh còn bị nhiễu bởi checkpoint full ở epoch 6 so với ablation epoch 1. HN-FPR của HACED cao hơn FPR trên toàn bộ mẫu âm cho thấy negative pool được chọn có độ khó cao hơn theo thước đo này.

Nếu dùng tập `S` cố định (âm ở mọi horizon), PairAcc của HACED theo năm horizon là **[0.7376, 0.7288, 0.6952, 0.6663, 0.6470]**; của w/o ranking là **[0.6874, 0.6850, 0.6652, 0.6294, 0.6059]**. Pool `S` khác `HN_k` ở các horizon dưới 72h; không trộn hai mẫu số này khi lập bảng hoặc so với supplement.


## 6. Bootstrap khoảng tin cậy và so sánh ghép cặp

### 6.1. Giao thức thực nghiệm bổ sung

Đã chạy **2,000 bootstrap replicates cho mỗi đơn vị cụm**, seed **20261031**, trên dự đoán đã lưu của **cả 13 checkpoint**. Không huấn luyện lại, không chọn lại checkpoint, không chọn/tối ưu ngưỡng sau bootstrap. Cohort test gồm 67,849 mẫu, 24,140 người bệnh, 27,427 đợt nằm viện và 40 bệnh viện.

Hai cách resample được tính riêng:

- **Patient-cluster bootstrap:** lấy 24,140 người bệnh với hoàn lại từ 24,140 người test. Mỗi người được chọn mang theo toàn bộ đợt nằm viện, landmark và năm nhãn/horizon; không resample từng dòng như các quan sát độc lập. Cách này mô tả bất định theo người bệnh trong hỗn hợp bệnh viện test đã quan sát.
- **Hospital-cluster bootstrap:** lấy 40 bệnh viện với hoàn lại từ 40 bệnh viện test, giữ toàn bộ người bệnh/đợt/landmark bên trong bệnh viện được chọn. Cách này kiểm tra độ nhạy khi thay đổi thành phần bệnh viện. Vẫn tính metric pooled theo mẫu, không đổi sang trung bình không trọng số của 40 metric bệnh viện. Đây không phải bootstrap hai tầng kết hợp với cách phía trên.

Trong mỗi cách, **cùng một bộ trọng số resample được dùng cho mọi mô hình**, giữ đúng pairing. Metric được tính lại riêng từng horizon rồi lấy trung bình năm horizon; sample size và prevalence được phép thay đổi theo cụm được chọn. Giữ nguyên average precision cho AUPRC, nội suy ROC cho R@10, ngưỡng 0.5 cho F1 và 15 equal-width bins cho ECE. R@10 được tính lại từ ROC trong từng draw; không coi nó là recall tại một ngưỡng vận hành cố định chọn trên validation.

Khoảng tin cậy là **95% percentile CI**, lấy quantile 2.5% và 97.5% với nội suy tuyến tính. Point estimate là metric của tập test gốc, không thay bằng bootstrap mean. Cả hai cách có **2,000/2,000 draw hợp lệ** ở tất cả năm horizon và mọi checkpoint; không phải loại draw thiếu lớp. Các CI bên dưới là **pointwise**, chưa điều chỉnh đồng thời cho nhiều model/metric/horizon.

Chênh lệch được tính trong từng draw theo `Δ = metric(HACED) − metric(comparator)`, rồi mới lấy percentile của Δ. Không suy ra CI của Δ bằng cách trừ hai đầu CI riêng của hai mô hình. Δ dương thuận lợi cho AUPRC/AUC/R@10/F1; Δ âm thuận lợi cho Brier/ECE.

### 6.2. CI của macro metrics trên tất cả checkpoint

Mỗi ô là **point estimate [CI 95%]**, thang 0–1. Các dòng ablation ở cuối bảng vẫn có giới hạn ngân sách 1 epoch so với full HACED chọn epoch 6.

**Patient-cluster bootstrap:**


| Mô hình / biến thể | AUPRC | AUC | R@10 |
|---|---:|---:|---:|
| HACED | 0.2254 [0.2012; 0.2546] | 0.9020 [0.8913; 0.9121] | 0.7277 [0.6985; 0.7567] |
| CARER | 0.1991 [0.1771; 0.2283] | 0.9007 [0.8909; 0.9104] | 0.7079 [0.6786; 0.7366] |
| KEDGN | 0.1850 [0.1633; 0.2135] | 0.8768 [0.8645; 0.8891] | 0.6571 [0.6271; 0.6879] |
| TFT-BCE | 0.1796 [0.1583; 0.2069] | 0.8730 [0.8586; 0.8866] | 0.6960 [0.6644; 0.7256] |
| ODE-GAT | 0.1767 [0.1556; 0.2041] | 0.8759 [0.8643; 0.8873] | 0.6460 [0.6148; 0.6790] |
| LSTM | 0.1735 [0.1537; 0.1985] | 0.8707 [0.8578; 0.8828] | 0.6416 [0.6092; 0.6729] |
| HiTANet | 0.1682 [0.1496; 0.1924] | 0.8719 [0.8593; 0.8838] | 0.6324 [0.5999; 0.6628] |
| GT-BEHRT | 0.1507 [0.1321; 0.1732] | 0.8535 [0.8398; 0.8671] | 0.6008 [0.5672; 0.6331] |
| ETHOS | 0.0723 [0.0627; 0.0856] | 0.7992 [0.7825; 0.8147] | 0.4752 [0.4401; 0.5100] |
| w/o monotonic | 0.1902 [0.1697; 0.2160] | 0.8935 [0.8825; 0.9037] | 0.6976 [0.6659; 0.7270] |
| w/o hard-negative rank | 0.1803 [0.1601; 0.2061] | 0.8796 [0.8670; 0.8915] | 0.6865 [0.6538; 0.7165] |
| w/o gate prior | 0.1846 [0.1636; 0.2108] | 0.8799 [0.8669; 0.8921] | 0.6824 [0.6511; 0.7136] |
| chronic-only | 0.1922 [0.1697; 0.2192] | 0.8858 [0.8737; 0.8963] | 0.6900 [0.6581; 0.7190] |


**Hospital-cluster bootstrap:**


| Mô hình / biến thể | AUPRC | AUC | R@10 |
|---|---:|---:|---:|
| HACED | 0.2254 [0.1996; 0.2559] | 0.9020 [0.8900; 0.9098] | 0.7277 [0.6940; 0.7548] |
| CARER | 0.1991 [0.1721; 0.2323] | 0.9007 [0.8894; 0.9116] | 0.7079 [0.6678; 0.7402] |
| KEDGN | 0.1850 [0.1616; 0.2132] | 0.8768 [0.8637; 0.8900] | 0.6571 [0.6189; 0.6932] |
| TFT-BCE | 0.1796 [0.1590; 0.2030] | 0.8730 [0.8609; 0.8830] | 0.6960 [0.6622; 0.7219] |
| ODE-GAT | 0.1767 [0.1521; 0.2107] | 0.8759 [0.8608; 0.8903] | 0.6460 [0.6038; 0.6956] |
| LSTM | 0.1735 [0.1507; 0.2042] | 0.8707 [0.8569; 0.8839] | 0.6416 [0.5998; 0.6809] |
| HiTANet | 0.1682 [0.1466; 0.1955] | 0.8719 [0.8579; 0.8861] | 0.6324 [0.5946; 0.6697] |
| GT-BEHRT | 0.1507 [0.1310; 0.1711] | 0.8535 [0.8374; 0.8675] | 0.6008 [0.5590; 0.6385] |
| ETHOS | 0.0723 [0.0604; 0.0881] | 0.7992 [0.7830; 0.8173] | 0.4752 [0.4337; 0.5141] |
| w/o monotonic | 0.1902 [0.1679; 0.2181] | 0.8935 [0.8798; 0.9027] | 0.6976 [0.6557; 0.7283] |
| w/o hard-negative rank | 0.1803 [0.1580; 0.2027] | 0.8796 [0.8636; 0.8896] | 0.6865 [0.6485; 0.7177] |
| w/o gate prior | 0.1846 [0.1613; 0.2093] | 0.8799 [0.8631; 0.8907] | 0.6824 [0.6480; 0.7161] |
| chronic-only | 0.1922 [0.1700; 0.2130] | 0.8858 [0.8702; 0.8957] | 0.6900 [0.6502; 0.7180] |


F1, Brier và ECE với đầy đủ CI cho cả 13 run, ở cả hai đơn vị bootstrap, được lưu trong `model_intervals.csv`; CI của cả sáu metric ở từng horizon nằm trong `horizon_intervals.csv`.

### 6.3. Chênh lệch AUPRC giữa HACED và từng comparator

Các CI dưới đây là **paired CI của ΔAUPRC**, không phải CI của từng mô hình. Cả 12 CI theo người bệnh và cả 12 CI theo bệnh viện đều nằm phía dương trong phân tích pointwise hiện tại.


| Comparator | ΔAUPRC | Patient CI 95% | Hospital CI 95% |
|---|---:|---:|---:|
| CARER | +0.02623 | [0.00542; 0.04581] | [0.00530; 0.04496] |
| KEDGN | +0.04034 | [0.01846; 0.06139] | [0.01989; 0.06126] |
| TFT-BCE | +0.04579 | [0.02837; 0.06463] | [0.02480; 0.06846] |
| ODE-GAT | +0.04865 | [0.02884; 0.06856] | [0.02495; 0.06791] |
| LSTM | +0.05191 | [0.03286; 0.07184] | [0.02599; 0.07334] |
| HiTANet | +0.05715 | [0.03861; 0.07735] | [0.03442; 0.07802] |
| GT-BEHRT | +0.07472 | [0.05341; 0.09669] | [0.05355; 0.09802] |
| ETHOS | +0.15311 | [0.12880; 0.17829] | [0.12916; 0.17986] |
| w/o monotonic | +0.03518 | [0.02026; 0.05172] | [0.01839; 0.05163] |
| w/o hard-negative rank | +0.04512 | [0.02943; 0.06210] | [0.02786; 0.06566] |
| w/o gate prior | +0.04076 | [0.02578; 0.05644] | [0.02468; 0.05889] |
| chronic-only | +0.03317 | [0.01742; 0.05124] | [0.01544; 0.05538] |


Khoảng Δ dương cho các ablation mô tả chênh lệch của **những checkpoint đã chạy**, vẫn chưa tách được tác dụng thành phần khỏi ngân sách huấn luyện. Khoảng này không biến ablation một epoch thành đối chứng cùng ngân sách.

### 6.4. So sánh HACED với CARER và ý nghĩa thực nghiệm

CARER là baseline có point estimate cao nhất cho AUPRC/AUC/R@10 trong các run đã lưu. Bảng dưới có Δ theo định nghĩa HACED trừ CARER:


| Metric | Δ point | Patient CI 95% | Hospital CI 95% |
|---|---:|---:|---:|
| AUPRC | +0.02623 | [0.00542; 0.04581] | [0.00530; 0.04496] |
| AUC | +0.00130 | [-0.00810; 0.01050] | [-0.01066; 0.01062] |
| R@10 | +0.01976 | [-0.00885; 0.04832] | [-0.01030; 0.05163] |
| F1 | +0.00646 | [-0.01928; 0.03322] | [-0.02123; 0.03976] |
| Brier | -0.00025 | [-0.00066; 0.00015] | [-0.00073; 0.00020] |
| ECE | +0.00453 | [0.00377; 0.00533] | [0.00365; 0.00539] |


- **AUPRC:** Δ = **+0.02623**; CI 95% theo người bệnh **[0.00542; 0.04581]**, theo bệnh viện **[0.00530; 0.04496]**. Cả hai CI không chứa 0. Mức tăng tương đối là **13.17%**, với patient CI **[2.59%; 24.31%]**, hospital CI **[2.39%; 23.52%]**; tỷ lệ được tính lại trong từng paired draw.
- **AUC, R@10 và F1:** CI của Δ đều chứa 0 ở cả hai đơn vị resample. Point estimate cao hơn chưa đủ để khẳng định lợi thế nhất quán dưới bootstrap cho các metric này.
- **Brier:** CI của Δ chứa 0. **ECE:** Δ dương và cả hai CI đều nằm trên 0, nghĩa là HACED có ECE cao hơn CARER trong phân tích này; không diễn giải thành ưu thế calibration của HACED.

CARER được nhận diện là baseline mạnh nhất từ các kết quả đã xem; các khoảng này không điều chỉnh cho quá trình lựa chọn comparator, checkpoint hoặc nhiều lần xem test. Chúng cung cấp bất định có điều kiện của các dự đoán hiện có, không phải một bộ kiểm định xác nhận được đăng ký trước. File CSV có `bootstrap_fraction_delta_gt_zero` để mô tả phân bố resample; đại lượng đó **không phải p-value**.

### 6.5. CI theo horizon của full HACED

Mỗi ô là point estimate [CI 95%]. Các CI theo horizon là pointwise; không phải một dải tin cậy đồng thời cho cả đường cong năm horizon.


| Horizon | AUPRC patient | AUPRC hospital | AUC patient | AUC hospital | R@10 patient | R@10 hospital |
|---|---:|---:|---:|---:|---:|---:|
| 6h | 0.1194 [0.0879; 0.1637] | 0.1194 [0.0938; 0.1657] | 0.9162 [0.8950; 0.9340] | 0.9162 [0.9013; 0.9283] | 0.7788 [0.7222; 0.8317] | 0.7788 [0.7306; 0.8168] |
| 12h | 0.1795 [0.1470; 0.2200] | 0.1795 [0.1497; 0.2193] | 0.9190 [0.9050; 0.9316] | 0.9190 [0.9034; 0.9294] | 0.7741 [0.7320; 0.8140] | 0.7741 [0.7390; 0.8052] |
| 24h | 0.2327 [0.2037; 0.2646] | 0.2327 [0.1996; 0.2708] | 0.9037 [0.8923; 0.9149] | 0.9037 [0.8923; 0.9116] | 0.7254 [0.6933; 0.7580] | 0.7254 [0.6902; 0.7572] |
| 48h | 0.2859 [0.2587; 0.3152] | 0.2859 [0.2546; 0.3143] | 0.8897 [0.8798; 0.8994] | 0.8897 [0.8753; 0.8993] | 0.6943 [0.6669; 0.7193] | 0.6943 [0.6560; 0.7220] |
| 72h | 0.3094 [0.2839; 0.3379] | 0.3094 [0.2717; 0.3406] | 0.8815 [0.8721; 0.8910] | 0.8815 [0.8668; 0.8916] | 0.6658 [0.6414; 0.6908] | 0.6658 [0.6264; 0.6943] |


### 6.6. Hình so sánh, artifact và khả năng tái lập

![Paired cluster bootstrap: chênh lệch HACED với từng comparator](../results/haced/eicu_mortality_external_hospital/bootstrap_patient_hospital_2000/paired_differences_main_metrics.png)

Hình dùng hai phương pháp resample riêng, cùng point estimate test gốc. Đường dọc tại Δ=0; các khoảng đi qua 0 chưa phân tách được hai checkpoint bằng CI pointwise tương ứng. [Bản PDF để xuất hình](../results/haced/eicu_mortality_external_hospital/bootstrap_patient_hospital_2000/paired_differences_main_metrics.pdf).

Artifact và script:

- [summary.json](../results/haced/eicu_mortality_external_hospital/bootstrap_patient_hospital_2000/summary.json): toàn bộ CI, số draw hợp lệ, seed, phương pháp, phiên bản thư viện và hash SHA-256 của 13 file dự đoán.
- [model_intervals.csv](../results/haced/eicu_mortality_external_hospital/bootstrap_patient_hospital_2000/model_intervals.csv): 13 run × 2 đơn vị × 6 macro metrics.
- [paired_differences.csv](../results/haced/eicu_mortality_external_hospital/bootstrap_patient_hospital_2000/paired_differences.csv): HACED trừ từng baseline/ablation ở cả sáu metric và hai đơn vị.
- [horizon_intervals.csv](../results/haced/eicu_mortality_external_hospital/bootstrap_patient_hospital_2000/horizon_intervals.csv): 13 run × 2 đơn vị × 5 horizon × 6 metrics.
- [replicates.npz](../results/haced/eicu_mortality_external_hospital/bootstrap_patient_hospital_2000/replicates.npz): toàn bộ metric trên từng replicate; giữ pairing qua cùng chỉ số draw. [relative_auprc_vs_carer.json](../results/haced/eicu_mortality_external_hospital/bootstrap_patient_hospital_2000/relative_auprc_vs_carer.json) lưu CI của phần trăm tăng AUPRC tương đối.
- [Script bootstrap](../tools/bootstrap_eicu_mortality_external_hospital.py) dùng NumPy/Numba trên CPU; không cần GPU. Self-test đối chiếu 35 trường hợp có score ties và trọng số cụm bằng 0 với dữ liệu resample mở rộng tường minh qua scikit-learn. Trên dữ liệu thực, cả 6 point metrics ở từng horizon của cả 13 run khớp artifact gốc trong sai số số học. Bước bootstrap hoàn tất trong khoảng **49 giây** ở lần chạy này, chưa tính thời gian viết báo cáo/hình.

Lệnh đã chạy từ root repository:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/azureuser/anaconda3/bin/python tools/bootstrap_eicu_mortality_external_hospital.py --replicates 2000 --seed 20261031 --threads 8
```

Script từ chối ghi đè output đã có; dùng `--output <thư_mục_mới>` nếu chạy lại. Các CI có điều kiện trên checkpoint, split và dữ liệu test đã dựng; **không bao gồm biến thiên do training seed, huấn luyện lại, chọn siêu tham số/checkpoint, sai số nhãn/death-time proxy**. Hospital bootstrap chỉ dùng 40 bệnh viện đã quan sát. Các giới hạn về ngân sách ablation và endpoint ở các mục trước vẫn áp dụng.


## 7. Phạm vi kết luận và nguồn truy vết

Các kết quả hỗ trợ việc HACED có khả năng phân biệt/xếp hạng nguy cơ tử vong nội viện trên **40 bệnh viện test giữ lại** trong protocol này, với ưu thế AUPRC/R@10 nhất quán theo horizon so với các baseline đã chạy. Đã bổ sung CI bootstrap có điều kiện và CI của chênh lệch checkpoint ở mục 6. Chưa có đánh giá huấn luyện nhiều seed, kiểm định xác nhận có điều chỉnh model selection/multiplicity, hoặc metric riêng từng bệnh viện/từng landmark trong các summary gốc. Nhiều landmark của cùng người/đợt nằm viện có tương quan; không coi 67,849 mẫu test là 67,849 người độc lập. Endpoint dùng proxy discharge-time, pseudo-notes có cấu trúc và lịch sử trong cùng đợt nằm viện là những đặc điểm cần giữ khi mô tả phạm vi khái quát của kết quả.

Nguồn nội bộ để kiểm tra và trích số liệu:

- Dataset: [dataset_manifest.json](../data/eicu_mortality_external_hospital/dataset_manifest.json), [label_stats.json](../data/eicu_mortality_external_hospital/label_stats.json), [split_hospital.json](../data/eicu_mortality_external_hospital/split_hospital.json). Hash SHA-256 của builder hiện tại khớp hash trong manifest: `f5c941ad2187a20a21f71e6e94dbaee56f058d8e341c3f671cce7fb3c14d2dad`.
- Build protocol: [build_eicu_mortality_external_hospital.py](../tools/build_eicu_mortality_external_hospital.py). Định nghĩa metric: [multihorizon.py](../src/haced/multihorizon.py), [metrics.py](../src/haced/metrics.py). Gate/ranking: [model.py](../src/haced/model.py), [sampling.py](../src/haced/sampling.py).
- Cấu hình: [HACED](../configs/haced_eicu_mortality_external_hospital.yaml), [baselines](../configs/baselines_eicu_mortality_external_hospital.yaml), [ablations](../configs/haced_eicu_mortality_external_hospital_ablations.yaml). YAML baseline hiện đặt mặc định 1 epoch/patience 1, khác các lần chạy cũ đã early-stop với patience 5; **số epoch trong các bảng lấy từ history/log thực tế**, không suy ra từ YAML hiện tại.
- Mỗi run: `results/haced/eicu_mortality_external_hospital/<run>/final_summary.json`, `results/test_metrics_fold_1.json`, `results/test_metrics_by_horizon_fold_1.csv`, `results/history_fold_1.csv`, `results/val_metrics_fold_1.json`, `predictions/preds_fold_1.csv` và `logs/`.
- Đã đối chiếu cả 13 run: summary khớp JSON test và trung bình metric từng horizon; checkpoint validation khớp epoch có validation AUPRC cao nhất; CSV dự đoán có cùng ID/thứ tự/nhãn/mask của 67,849 mẫu test, và F1/Brier tính lại khớp các metric đã lưu.


### Nguồn và kiểm tra cho các thống kê bổ sung

- [dataset_statistics.json](haced_eicu_mortality_external_hospital_dataset_statistics.json) lưu toàn bộ số đếm và quantile đã tính: theo split, landmark, split×landmark, bệnh viện, từng xét nghiệm, các slot/tag, candidate/HN/stable-HN và phân tích dự đoán test. File chỉ chứa số liệu tổng hợp, không chứa danh sách patient/sample IDs.
- Đọc toàn bộ `patients_multihorizon.jsonl`; đối chiếu sample IDs với split, nhãn với `label_stats.json`, công thức candidate với sáu slot và thống kê xét nghiệm/cửa sổ với manifest. Số ICU stays nguồn và ICU LOS được nối từ `patient.csv.gz` theo các hospital stays đã giữ. Các con số source staging lấy từ manifest của builder.
- SHA-256 của JSONL đã quét: `0476f33745313d75234b90a6f00f7b47ff1e9f1fac5e1d62d148728a2e8aecec`. Quantile dùng nội suy tuyến tính, SD dùng mẫu số N. Các tần suất được làm tròn sau khi tính tỷ lệ từ số đếm đầy đủ.
- Các thống kê dataset mới là phân tích mô tả trên cohort đã dựng, không phải các lần huấn luyện bổ sung. Các kết quả thí nghiệm và giới hạn ngân sách epoch trong mục 4–5 vẫn áp dụng.
