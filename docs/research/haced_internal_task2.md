# HACED-internal cho task 2

## Đích dự đoán và dữ liệu

Với mỗi lần điều trị đích được quan sát, dự đoán nhãn tái phát đột quỵ từ **các lần điều trị lịch sử đã hoàn tất trước khi lần đích bắt đầu**. Không dùng thời điểm hay nội dung lâm sàng của lần đích làm predictor. Đây là phân loại có điều kiện trên một lần quay lại được thu thập, không phải nguy cơ tái phát trong một horizon cố định.

Giữ nguyên cohort và nhãn của dataset v2.2.3: 2.237 sample, 1.486 bệnh nhân, 113 nhãn tái phát và 2.124 nhãn không tái phát. Nhãn được trích xuất tự động; thẩm định lâm sàng còn chờ thực hiện. Task này không có ca tiên phát được diễn đạt rõ trong nhóm âm. Không cần build lại nhãn/cohort; xây thêm feature view theo fold.

- Mỗi lịch sử được sắp theo thời điểm hoàn tất điều trị; sáu sample cần đổi thứ tự so với nguồn. Thời gian tương đối lấy mốc từ lần lịch sử đầu tiên, không từ lần đích.
- Cấu trúc: tuổi, giới, sinh hiệu, điểm thần kinh, ICD-10 ba ký tự, tình trạng thuốc/can thiệp/hành vi được ghi rõ và mask thiếu dữ liệu. Từ vựng, chuẩn hóa, quantile và đồ thị chỉ fit trên **các lượt lịch sử duy nhất của bệnh nhân train**.
- Văn bản: giữ tất cả token, chia segment, mã hóa bằng ViHealthBERT đóng băng và khóa revision; giữ riêng từng segment. Query từ cấu trúc attend lên các vector segment, có trọng số token mass. Đây là attention mức segment, khác attention token của HACED gốc.
- Không tạo dữ liệu lab hoặc ECG giả từ văn bản. Không dùng source batch, kết luận LLM hay bằng chứng nhãn làm predictor. Các khối cấu trúc suy ra từ trích xuất rule vẫn có thể có sai số.
- Thời điểm hoàn tất encounter là proxy về tính sẵn có; chưa có timestamp từng item để loại trừ mọi cập nhật muộn trong hệ thống bệnh viện.

## Kiến trúc và objective

```mermaid
flowchart LR
    S[Historical structured variables and masks] --> F[Visit-local multimodal fusion]
    N[Frozen historical note segments] --> F
    F --> C[Causal GRU and state pooling]
    C --> P[Predict next historical content from its prefix]
    U[Fixed observed historical content] --> R[Masked residual]
    P -->|Stop gradient| R
    R --> I[Innovation projection and recency pooling]
    C --> G[Patient-conditioned gate]
    I --> G
    G --> M[Weighted mixture]
    M --> H[Single linear binary head]
    P --> L[Masked prefix prediction loss]
    U --> L
```

Tại lượt lịch sử \(t\), fusion tạo \(h_t\); GRU nhân quả tạo \(c_t\). Predictor nhận \(c_{t-1}\) và khoảng cách lịch sử \(\Delta_t\), dự đoán reference \(\hat u_t\). Reference \(u_t\) gồm cấu trúc được chuẩn hóa và note embedding đóng băng, không phải target embedding cùng được classifier học tự do.

\[
r_t=m_t\odot[u_t-\operatorname{stopgrad}(\hat u_t)],\qquad
z=\alpha\,z_{state}+(1-\alpha)\,z_{innovation},\qquad
\hat p=\sigma(w^\top z+b).
\]

State được LayerNorm sau pooling; innovation được LayerNorm theo lượt trước recency pooling. Norm của innovation sau pooling vẫn có thể phụ thuộc lịch sử, nên gate không phải tỷ phần đóng góp đã hiệu chuẩn. Gate phụ thuộc hai stream, số lượt và độ dài lịch sử, không có prior horizon. Lượt đầu và cặp lượt chồng thời gian không được tạo innovation. Khi không có innovation hợp lệ, gate state bằng đúng 1. Có 1.135 sample chỉ có một lượt lịch sử, nên không thể giả định mọi sample đều có tín hiệu thay đổi cá nhân.

\[
\mathcal L=\operatorname{BCE}(y,\hat p)+0.05\,\mathcal L_{prefix},
\]

trong đó \(\mathcal L_{prefix}\) là Huber trên các tọa độ thực sự quan sát được, chỉ dùng cặp lịch sử không chồng thời gian. Cặp lịch sử xuất hiện trong nhiều sample được inverse-frequency weighting trong train để không bị tính lặp quá mức. BCE dùng prevalence tự nhiên. Stop-gradient chặn gradient phân loại trực tiếp vào predictor qua residual; các tham số state/fusion dùng chung vẫn nhận gradient phân loại.

Loại bỏ monotonicity nhiều horizon, prior horizon, counterfactual aging, hard-negative ranking và event-time loss. Chỉ head đọc mixture trong mô hình chính, tránh đường nối tắt qua hai stream riêng. “State/innovation” là định nghĩa tính toán; không tự chứng minh hai trạng thái cấp/mạn về lâm sàng.

| Vấn đề reviewer nêu | Cách xử lý trong phiên bản này |
|---|---|
| Reference có thể bị ảnh hưởng bởi tương lai | Fusion cục bộ theo lượt, GRU nhân quả, predictor từ tiền tố; test prefix invariance trên model đã train |
| Residual và representation cùng học chưa đủ chứng minh innovation | Reference content cố định, mask quan sát, detach predictor trong nhánh phân loại; so prediction error với các reference đơn giản |
| Gate bị prior định hướng hoặc bị head bỏ qua | Bỏ prior horizon; main head chỉ đọc mixture; fixed-gate, bypass và can thiệp stream là các đối chứng riêng |
| Thiếu đối chứng và bất định | Tám đối chứng, train lại cả baseline hai chế độ đầu vào; nested patient CV, ba seed và patient bootstrap |
| Ý nghĩa lâm sàng, độ chính xác nhãn, khái quát nguồn khác | Định nghĩa lại đúng task có điều kiện trên lần khám quan sát; chưa có gold-label adjudication hoặc external validation, nên không coi là đã giải quyết |

## Baseline và đối chứng

| Nhóm | Các phương pháp | Phạm vi thích nghi |
|---|---|---|
| Tuyến tính | Last-visit LR; last + mean LR | Cùng biến cấu trúc và frozen note representation; tuning C |
| Chuỗi | GRU, LSTM, HiTANet | Binary head; chỉ lịch sử; giữ core repository khi có |
| Attention/convolution | RETAIN-inspired, AdaCare-inspired | Các triển khai thích nghi, không tuyên bố tái lập implementation chính thức |
| Graph/variable | ODE-GAT, GT-BEHRT, KEDGN | View kiểu dữ liệu lâm sàng, fit graph/bin/vocabulary trong train; core cũ giữ nguyên |
| Khác | CARER, TFT binary | Tái dùng encoder core, đổi downstream binary head; CARER không dùng rationale đích |
| Clinical token LM | ETHOS-style | Token lâm sàng không có nhãn; pretrain LM hai epoch trên prefix train rồi fine-tune binary; không phải zero-shot ETHOS gốc |

Mỗi phương pháp chạy hai chế độ: cấu trúc + văn bản và chỉ cấu trúc. KEDGN chỉ cấu trúc vẫn có embedding mô tả biến, không có note bệnh nhân. GT-BEHRT bỏ padding graph/node có mask và recompute activation để giảm bộ nhớ; giữ mọi node thật. Kiểm tra tương đương output và gradient với core gốc.

Tám đối chứng multimodal: shared backbone cùng auxiliary objective; state-only; generic dual stream; recent-visit stream; ordinary residual trong latent space; fixed gate; direct-stream bypass; bỏ prediction loss. Shared backbone, dual, recent và ordinary residual điều chỉnh hidden width để gần ngân sách tham số mô hình chính (sai lệch dưới 4% tại các cấu hình đã test). Các đối chứng còn lại báo cáo số tham số thực, không coi tham số dư không sử dụng là năng lực mô hình.

## Đánh giá và kiểm tra

- Nested CV: năm outer fold theo **bệnh nhân**, giữ nguyên outer split task 2 trước; ba inner fold theo bệnh nhân để tuning. Grid hidden size 32/64; LR C = 0.1/1/10. AdamW, learning rate 0.001, weight decay 0.001, dropout 0.2, batch 32; tối đa 12 epoch inner. Epoch cuối là trung vị best epoch inner.
- Mỗi neural model có ba seed cuối; LR deterministic một seed. Calibration slope/intercept và F1 threshold chỉ fit từ inner OOF; slope không âm, và nếu đạt biên 0 thì intercept trả về prevalence train. Báo cáo ensemble trung bình các xác suất đã calibration; seed variability báo riêng. Không dùng test để chọn model, epoch hay threshold.
- AP là tiêu chí tuning chính do prevalence 5,05%. Báo cáo thêm AUROC, F1, sensitivity/specificity, Brier, calibration, recall ở ngưỡng FPR 10% chọn trong inner; trình bày cả fold mean/SD và pooled OOF. Bootstrap theo bệnh nhân 1.000 lần cho CI; paired AP difference là thăm dò, chưa hiệu chỉnh nhiều so sánh. CI có điều kiện trên các model đã fit, không bao trùm toàn bộ bất định do huấn luyện lại.
- Kiểm tra cơ chế: thay gate/triệt stream ở inference; prefix bất biến khi sửa nội dung tương lai; lỗi predictor trên cặp lịch sử test so với train mean và carry-forward. Không diễn giải can thiệp representation thành hiệu ứng nhân quả lâm sàng.
- Kiểm tra độc lập: manifest nguồn, thứ tự lịch sử, split disjoint, train-only transforms, inner OOF/tuning/epoch/calibration, phát lại checkpoint cuối và kiểm tra gate/mask. Nguồn giao dữ liệu chỉ dùng phân tầng audit; mất cân bằng nhãn giữa nguồn là hạn chế thực nghiệm quan trọng.

Đợt chạy đầy đủ có 180 model/mode/fold job: 14 model × hai mode × năm fold và tám đối chứng × năm fold. Tổng cộng 500 model cuối và 1.140 inner fit. Không so trực tiếp số điểm với benchmark cũ như cùng feature protocol, dù giữ cùng cohort và outer folds.

## Chạy lại

Chạy từ repository, sau khi kích hoạt `conda activate mimiciv`:

```bash
python -u tools/run_bachmai_internal.py
python -u tools/audit_bachmai_internal.py
python tools/report_bachmai_internal.py
```

Config: `configs/bachmai_internal.yaml`. Kết quả đầy đủ: `results/bachmai_haced_internal_v4/`. Cùng lệnh training hỗ trợ tiếp tục checkpoint cùng run identity. Thay đổi training code/config cần output phiên bản riêng; không dùng `--smoke` hoặc `--models` cho báo cáo full. Các core/task cũ không sửa đổi. Phần phân tích dataset LLM-supported trước đó không thay đổi.
