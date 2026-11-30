# Nhận xét của reviewer về bài báo HACED

Tài liệu này tổng hợp bằng tiếng Việt các nhận xét đã nhận từ bốn reviewer và AI reviewer. Các con số và mô tả dưới đây được trình bày theo nội dung review; đây không phải bản kiểm chứng độc lập kết quả hoặc bản phản hồi rebuttal.

## Reviewer f3wn

**Tiêu đề:** Insufficient clinical grounding and validation of the core methodological contribution  
**Rating:** 4 — Ok but not good enough - rejection  
**Confidence:** 4

### Điểm mạnh

- Bài toán điều chỉnh bằng chứng lâm sàng theo các khoảng thời gian dự báo có ý nghĩa thực tiễn.
- Chia dữ liệu theo bệnh nhân và kiểm tra thời điểm thông tin khả dụng giúp tăng độ chặt chẽ của đánh giá hồi cứu.
- Nghiên cứu đánh giá nhiều bệnh, nhiều horizon; kết quả trên stroke có triển vọng.

### Hạn chế

1. **Ý nghĩa lâm sàng của dự báo chưa rõ.** Kết cục dựa trên mã ICD, nhưng thời điểm biến cố và quy tắc xác định follow-up chưa được mô tả đầy đủ trong bài chính. Không có calibration hay external validation; kết quả hỗ trợ trực tiếp hơn cho dự báo kết cục được ghi nhận trong cohort so với ước lượng nguy cơ stroke tuyệt đối đáng tin cậy.
2. **Giá trị tăng thêm của kiến trúc chưa được cô lập.** Các thành phần attention, recurrent, gate và prediction head đều quen thuộc. Đóng góp tiềm năng nằm ở phân tách acute–chronic và kết hợp theo horizon, nhưng chưa được so sánh thuyết phục với predictor đa horizon đơn giản hơn sử dụng cùng inputs và training objectives.
3. **Diễn giải acute–chronic thiếu xác nhận trực tiếp.** Learned residual và recurrent representation không tự chứng minh sự phân tách có ý nghĩa lâm sàng. Gate trend được khuyến khích bởi prior; prediction head còn nhận trực tiếp hai stream và có thể hoạt động không phụ thuộc gated mixture.
4. **Thiếu đối chứng và đánh giá độ ổn định.** Cần so sánh residual với recent representation thông thường, fixed gate với horizon-conditioned gate, và head có/không có direct stream inputs. Kết quả một run, không có uncertainty, hạn chế kết luận, nhất là với AMI và AKI.

### Câu hỏi reviewer đặt ra

1. Prediction timestamp, event timestamp và quy tắc follow-up chính xác là gì? Phân biệt biến cố mới với bệnh đã có hoặc mã chẩn đoán lặp lại như thế nào?
2. Ngoài kiến trúc và gate prior, bằng chứng nào hỗ trợ diễn giải acute–chronic? Temporal encoder có causal mask để reference state chỉ biểu diễn các visit trước đó không?
3. Những so sánh nào hiện có cô lập residualization và horizon-dependent routing khi inputs, capacity và auxiliary objectives được ghép tương ứng?

## Reviewer Fj8D

**Tiêu đề:** The claimed acute–chronic decomposition is not adequately established  
**Rating:** 2 — Strong rejection  
**Confidence:** 5

### Điểm mạnh

- Cohort lớn, gồm 321.509 samples từ 100.163 patients theo mô tả trong bài; chia theo bệnh nhân và kiểm tra thời điểm khả dụng của notes cùng các historical inputs.
- Việc xét follow-up không đầy đủ phù hợp với bài toán dự báo tích lũy. Reviewer ghi nhận stroke macro-AUPRC tăng từ 0,1367 lên 0,1595 và Recall@FPR10 tăng từ 0,3580 lên 0,3936 so với baseline mạnh nhất được nêu.
- Bài có nhiều baseline và component ablation; tác giả cũng nêu gate coefficients không phải causal attribution đầy đủ.

### Hạn chế

1. **Chưa xác lập được ý nghĩa lâm sàng của hai stream.** Chronic state chỉ được học thông qua prediction; acute state là hiệu giữa visit representation và phép chiếu của preceding state. Cả hai mạng có thể mã hóa bất kỳ feature nào hữu ích cho loss, nên residual không nhất thiết là thay đổi cấp tính.
2. **Xu hướng của gate một phần được áp đặt.** Prior khuyến khích trọng số acute cao ở horizon ngắn và chronic cao ở horizon dài. Figure 3, nếu chỉ khớp xu hướng này, không chứng minh mô hình tự khám phá được quy luật lâm sàng.
3. **Ablation chưa cô lập đổi mới chính; nhiều mức tăng chưa chắc chắn.** Chưa có so sánh trực tiếp giữa residual với recent-visit hoặc two-stream representation không bị ràng buộc tương tự. Theo bảng bài báo, full so với chronic-only tăng macro-AUPRC 0,0051 cho stroke, 0,0038 cho AMI và 0,0026 cho AKI. AMI/AKI cũng chỉ hơn baseline mạnh nhất một mức nhỏ; mọi cấu hình được báo cáo từ một run, không có uncertainty.
4. **Khả năng tổng quát hóa chưa được kiểm tra.** Nghiên cứu dùng một nguồn MIMIC và kết cục theo ICD; chưa có external cohort để xem các pattern học được có chuyển sang nguồn khác hay không.

### Câu hỏi reviewer đặt ra

1. Bằng chứng nào cho thấy hai stream biểu diễn thay đổi cấp tính và burden dai dẳng, thay vì chỉ là hai tập feature dự báo không được ràng buộc?
2. Nên diễn giải Figure 3 thế nào khi gate prior đã khuyến khích xu hướng acute-to-chronic?
3. Có uncertainty estimates cho mức tăng của AMI/AKI không? Nếu không, cần nêu rõ những khác biệt đó chưa được xác nhận.

Reviewer cho biết bằng chứng về giá trị riêng của residual cùng uncertainty estimates sẽ có thể thay đổi đáng kể đánh giá của họ.

## Reviewer 7znS

**Tiêu đề:** Review  
**Rating:** 6 — Marginally above acceptance threshold  
**Confidence:** 3

### Điểm mạnh

- Leakage audit được thực hiện cẩn thận, đặc biệt với admission/discharge filtering và dùng storetime thay cho charttime để xác định note availability.
- Định nghĩa acute stream bằng residual so với chronic state có động cơ lâm sàng rõ, thay vì đồng nhất acute với recent.
- Hard-negative construction nhắm đến một dạng lỗi thực tế; tỷ lệ hard-negative được báo cáo cho thấy đây không phải một trường hợp biên nhỏ.
- Phân tích theo horizon và gate vượt ra ngoài macro metrics, đồng thời thể hiện xu hướng acute-to-chronic trong routing coefficients.
- Ablation tách các auxiliary losses và báo cáo chronic-only vẫn cạnh tranh trên AKI.

### Hạn chế

1. Performance tuyệt đối trên stroke và AMI còn thấp; bài chưa thảo luận đầy đủ khả năng sử dụng để ra quyết định lâm sàng ở mức đó.
2. Mức tăng so với baseline mạnh nhất lớn trên stroke nhưng nhỏ trên AMI/AKI. Việc abstract và introduction nhấn mạnh stroke có thể tạo ấn tượng quá cao về mức cải thiện điển hình.
3. Không có significance testing, dù phần diễn giải kết quả dựa vào những chênh lệch nhỏ mà chính bài lưu ý không nên coi là có ý nghĩa thống kê.
4. Đánh giá chỉ trên một cohort, góp phần giữ đề xuất ở mức borderline thay vì rõ ràng chấp nhận.

### Câu hỏi reviewer đặt ra

1. Có thể cung cấp bootstrap confidence intervals hoặc multi-seed variance cho Table 1, đặc biệt với AMI/AKI, nơi chênh lệch so với TFT-BCE nhỏ không?
2. Có ablation so sánh notes với structured data alone, độc lập với acute–chronic decomposition, hay không?

## Reviewer U8ak

**Rating:** 6 — Marginally above acceptance threshold  
**Confidence:** 3

### Điểm mạnh

- Phân biệt chronic burden tích lũy với acute innovation tương đối theo bệnh nhân có động cơ lâm sàng rõ hơn việc xem gần đây đồng nghĩa cấp tính.
- Reviewer đánh giá thiết kế structured-to-note cross-attention và structured anchor là hợp lý; reviewer hiểu bài mô tả một structured-only path khi không có note.
- Cohort construction chú ý temporal leakage: completed historical admissions, giới hạn thời gian labs và note availability; bài báo báo cáo loại 7.491 notes sau index theo audit của mình.
- Các thành phần masking, monotonic regularization và hard-negative ranking nhắm đến các vấn đề có ý nghĩa trong bài toán.
- Đánh giá trên ba bệnh, năm horizon và nhiều nhóm baseline; kết quả stroke nổi bật.
- Bài thừa nhận gate không phải causal attribution, thiếu external validation, chưa đánh giá runtime/memory và hạn chế của những chênh lệch nhỏ từ một run.

### Hạn chế

1. **Decomposition chưa được xác nhận thực nghiệm.** Chưa có đối chứng ghép chặt multimodal encoder, parameter budget và objective với một shared representation hoặc generic two-stream model. Hiệu quả quan sát được có thể đến từ capacity, hai pathways, fusion hay auxiliary losses. Reviewer đề nghị thêm shared-backbone, generic two-stream, recent-only controls và phân tích các ca có thể diễn giải ở mức visit/patient.
2. **Gate vừa chịu prior vừa có đường bypass.** Prior trong supplement làm acute mass giảm từ 0,7778 ở 7 ngày xuống 0,2353 ở 365 ngày; Figure 3 có xu hướng tương tự. Prediction head nhận trực tiếp các stream cùng gated mixture, nên gate không phải bottleneck hay lời giải thích trung thực tự thân. Reviewer đề xuất fixed-to-prior, flat/reversed prior, gate-only và sensitivity controls.
3. **Chưa rõ sự tương ứng giữa baseline và HACED.** Cần làm rõ từng baseline dùng notes hay không, note encoder/fusion, joint hay task-specific training, parameter counts và tuning budgets. Nếu input và capacity không tương ứng thì khó quy mức tăng cho decomposition.
4. **Thiếu survival/hazard baselines và thảo luận censoring.** Reviewer nêu DeepHit, Dynamic-DeepHit, Nnet-survival/logistic hazard và Cox-Time như các đối chứng liên quan. Survival models có thể dùng censoring trong likelihood và tạo cumulative risk đơn điệu theo cấu trúc, thay vì dùng soft penalty.
5. **Hard-negative construction chưa đủ tái lập và pool quá rộng.** Thiếu danh sách code/procedure đầy đủ, luật xử lý narrative, negation, evidence aggregation và pair sampling. Khoảng 60,5–84,6% observed negatives được gắn candidate theo bài, nên cần chứng minh pool thực sự giàu các ca gây nhầm lẫn.
6. **Đánh giá lâm sàng chưa đầy đủ cho risk model.** Thiếu Brier, calibration curves, intercept/slope, decision-analytic measures và external validation; weighted BCE và ranking có thể ảnh hưởng calibration.
7. **Hiệu năng tính toán và khả năng tái lập chưa được mô tả đầy đủ.** Cần trainable parameters, training/inference time, memory, seed policy và implementation availability.

### Câu hỏi reviewer đặt ra

1. Với từng baseline, inputs, notes, encoder, fusion, cách train theo bệnh/horizon, parameter count và tuning budget là gì?
2. Gate priors được xác định thế nào, trước hay sau khi xem validation/test, riêng từng bệnh hay chung? Có bằng chứng prediction phụ thuộc gated mixture và có các control fixed/flat/reversed/no-prior hoặc gate-only không?
3. Có bao nhiêu model, có train chung bệnh hay không, sample được batch thế nào và baselines có dùng cùng protocol không?
4. Pipeline hard-negative đầy đủ là gì; xử lý code, procedure, narrative, negation, rule-out và pair sampling ra sao; có validation độc lập về độ confusable không?
5. Vì sao chọn masked cumulative BCE với monotonic penalty thay vì discrete-time hazard/survival likelihood, và objective hiện tại có thể bỏ qua thông tin follow-up nào?

Reviewer cho rằng kết luận tập trung vào predictive utility sẽ có cơ sở hơn kết luận mạnh về ngữ nghĩa học được của các stream nếu thiếu thêm bằng chứng cơ chế.

## AI reviewer

**Rating và confidence:** Không được nêu trong nội dung AI review đã cung cấp.

### Điểm mạnh

- Residualization theo chronic state trước đó thể hiện ý tưởng acuity phụ thuộc nền của từng bệnh nhân, thay vì coi mọi thông tin gần đây đều cấp tính.
- Kiểm soát thời gian khả dụng của lịch sử, labs và notes giải quyết một nguy cơ leakage quan trọng trong mô hình EHR có văn bản.
- Báo cáo theo horizon cho thấy lợi thế AMI Recall@FPR10 không được duy trì ở hai horizon dài nhất.
- Bài giới hạn cách diễn giải gate: xu hướng được gọi là prior-aligned và head nhận trực tiếp các stream, thay vì coi gate coefficients là causal attribution.

### Hạn chế

1. **Chronic-only đã giữ phần lớn cải thiện stroke theo các bảng trong bài.** Reviewer tính chronic-only giữ 78% mức tăng AUPRC, 89% mức tăng AUC và 64% mức tăng Recall@FPR10 so với các baseline được chọn làm mốc. Điều này hỗ trợ chronic pathway rõ hơn kết luận rằng decomposition là nguyên nhân tạo cải thiện.
2. **Objective không định danh residual là acute innovation.** Không có ràng buộc dự báo/tái tạo làm projection trở thành expected next state, hoặc bảo đảm hai stream tách biệt; head cũng có thể bypass gate.
3. **Weighted BCE gây khó khăn cho diễn giải xác suất.** Positive weights khác theo horizon biến đổi thang score; monotonicity penalty khi đó so sánh những score trên các thang khác nhau. Thiếu weight values và calibration làm yếu diễn giải cumulative probabilities.
4. **Follow-up và estimand chưa được xác định đủ rõ.** Chưa nêu rõ cách xây dựng follow-up, xử lý death, outcome ascertainment và giả định censoring; masking không tự xác nhận các điều kiện đó. Reviewer đề nghị xem xét censoring-aware time-to-event modeling.
5. **Thiếu đặt nghiên cứu trong bối cảnh công trình liên quan.** AdaCare nghiên cứu biến thiên lâm sàng ngắn/dài hạn; DeepAlerts mô hình hóa quan hệ giữa các horizon cảnh báo. Theo reviewer, hai công trình không dự đoán trực tiếp residual formulation của HACED nhưng thu hẹp phạm vi novelty có thể khẳng định.
6. **Chưa chứng minh được ưu thế ổn định ngoài stroke.** Chênh lệch AMI/AKI nhỏ và không có uncertainty; giá trị recall được báo cáo chưa đủ chứng minh robustness hay operational utility.

### Đề xuất và chi tiết cần làm rõ

- Phân tích false positives/false negatives theo hard-negative status, prior target disease, note availability, history length và horizon.
- Làm rõ thứ bậc đóng góp: patient-relative residualization là đề xuất trung tâm; masking, monotonicity, ranking và gate regularization là các thành phần hỗ trợ.
- Thêm sơ đồ task definition nêu prediction index, completed history, follow-up, cumulative labels và cách train theo bệnh.
- Định nghĩa cách tính “normalized note contribution” trong Figure 3(b); công bố prior để đối chiếu Figure 3(a).
- Định nghĩa `msmax`, đơn vị và chuẩn hóa các biến thời gian; mô tả phân phối lấy cặp positive–hard-negative trong minibatch và tolerance của monotonicity metric.

## Những chủ đề được nhiều reviewer cùng nêu

| Chủ đề | Nhận xét chung |
|---|---|
| Ý nghĩa acute–chronic | Cần bằng chứng độc lập rằng stream/residual tương ứng với các khái niệm lâm sàng được đặt tên. |
| Gate và prior | Xu hướng gate được prior khuyến khích; direct stream inputs cho phép head bypass mixture. Cần đối chứng và diễn giải thận trọng. |
| Đối chứng cơ chế | Cần shared backbone, recent-only, generic two-stream và các so sánh routing phù hợp về inputs, capacity và objective. |
| Clinical task và follow-up | Cần làm rõ prediction/event timestamps, biến cố mới, repeated coding, outcome ascertainment, censoring và death. |
| Uncertainty và khả năng tổng quát | Single-run, chênh lệch nhỏ và một nguồn dữ liệu hạn chế kết luận; cần uncertainty và external validation. |
| Calibration và clinical utility | Cần làm rõ ý nghĩa xác suất, calibration và khả năng hành động tại các operating points có ý nghĩa lâm sàng. |
| Hard negatives và modality | Cần mô tả, kiểm chứng hard-negative pool; làm rõ sự tương ứng của baseline và contribution riêng của notes. |
