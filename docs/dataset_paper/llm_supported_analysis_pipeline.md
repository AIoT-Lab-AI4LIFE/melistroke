# Pipeline phân tích dataset đột quỵ có LLM hỗ trợ

Tài liệu mô tả cách triển khai hiện tại trong `src/bachmai_analysis/v2`, phiên bản `2.0.0`. Ngày cập nhật tài liệu: **12/11/2026**. Phần thực nghiệm sử dụng bộ kết quả được tạo ngày **08/11/2026**; các con số trong phần đó là một snapshot, có thể thay đổi khi bổ sung dữ liệu.

Mục tiêu là mô tả đặc điểm bệnh nhân, yếu tố nguy cơ, biểu hiện lâm sàng, chăm sóc, kết quả nội trú và các biến cố quan sát được trong hồ sơ Bạch Mai. LLM hỗ trợ chuyển một phần văn bản bệnh án thành biến nghiên cứu có bằng chứng nguồn. Việc liên kết hồ sơ, xây dựng tập phân tích, tính thống kê và tạo báo cáo do code thực hiện.

Hai chế độ `rules_only` và `selective_llm` sử dụng cùng câu hỏi nghiên cứu, định nghĩa bảng và phương pháp thống kê. Vì vậy, cấu trúc hai report giống nhau; khác biệt nằm ở thông tin đầu vào được trích xuất và tập bệnh nhân/đợt điều trị được chọn.

## 1. Nguồn dữ liệu và đơn vị phân tích

Chỉ đọc JSON đã khử định danh từ các thư mục được khai báo trong [sources.py](../../src/bachmai_analysis/v2/sources.py). Excel và thư mục JSON chưa khử định danh không tham gia pipeline này.

| Đợt dữ liệu | Thư mục JSON được đọc, tính từ `data/raw/BachMai` | Thông tin nguồn dùng trong nghiên cứu |
|---|---|---|
| BN1 | `BN1/raw-by-code-deid` | Bác sĩ xác nhận người bệnh hiện có hoặc đã từng có đột quỵ |
| BN2 | `BN2/benh-an-dot-2-by-code-deid` | Bác sĩ xác nhận người bệnh hiện có hoặc đã từng có đột quỵ |
| BN3 | `BN3/benh-an-dot-3-by-code-deid` | Bác sĩ xác nhận người bệnh hiện có hoặc đã từng có đột quỵ |
| BN4 | `BN4/mimic-by-code-deid` | Nguồn hỗn hợp; cần đánh giá bằng chứng đột quỵ trong hồ sơ |

Xác nhận ở BN1–BN3 hỗ trợ xác định **bệnh nhân từng/có đột quỵ**, không xác nhận mọi lần điều trị của họ đều là đột quỵ cấp hoặc tái phát.

Pipeline phân biệt các đơn vị sau:

- **JSON object:** một bản ghi nguồn; có thể lặp giữa các file hoặc các đợt giao dữ liệu.
- **Encounter:** hồ sơ điều trị sau đối soát và hợp nhất các phiên bản nguồn.
- **Patient:** người bệnh được liên kết từ định danh nguồn và sử dụng mã nghiên cứu trong dữ liệu phân tích.
- **Index admission:** đợt nội trú sớm nhất trong dữ liệu có bằng chứng hỗ trợ đột quỵ cấp, ngày vào viện hợp lệ và không thuộc nhóm bị cách ly do lỗi định danh. Đây là đợt chỉ số quan sát được, không mặc nhiên là đột quỵ đầu tiên trong đời.
- **Subsequent contact/event:** lần liên hệ hoặc biến cố sau đợt chỉ số; cần phân biệt với điều trị tiếp diễn của cùng đợt bệnh.

## 2. Sơ đồ tổng thể

Sơ đồ dùng tên **LLM** tổng quát. Tên checkpoint thực nghiệm được trình bày riêng ở mục 7.

```mermaid
flowchart TD
    A["Deidentified JSON records"] --> B["Source audit, deduplication and cleaning"]
    B --> C["Clinical rules and evidence segmentation"]
    C --> D["Rule-derived variables"]
    C --> E["Select unresolved fields with textual evidence"]
    E --> F["LLM extraction with evidence IDs<br/>Bounded thinking and direct JSON fallback"]
    F --> G{"Complete response and valid schema?"}
    G -->|No| H["Record unresolved tasks<br/>Stop complete-report generation"]
    G -->|Yes| I["Validate individual claims<br/>Evidence, context, value and timing"]
    D --> J["Merge supported additions<br/>Retain Unknown and review conflicts"]
    I --> J
    J --> K["Patient cohorts, index admissions and timelines"]
    K --> L["Descriptive statistics and exploratory comparisons"]
    L --> M["English tables, figures and report"]
    J -.-> N["Physician review<br/>Clinical adjudication pending"]
```

Nhánh rule luôn tạo được bộ biến cơ sở và danh sách trường chưa rõ. Khi không có task đủ điều kiện gửi LLM, hồ sơ tiếp tục sử dụng giá trị rule hoặc `Unknown`. Kiểm tra hoàn tất phản hồi và kiểm tra hỗ trợ lâm sàng cho từng kết luận là hai bước khác nhau: một request có thể hoàn tất nhưng có kết luận bị loại do thiếu bằng chứng.

Nhánh bác sĩ rà soát trong sơ đồ thể hiện bước thẩm định còn cần thực hiện. Phiên bản hiện tại đã xuất dữ liệu phục vụ rà soát, chưa tự động coi các kết luận là đã được bác sĩ xác nhận hoặc nhập lại kết luận thẩm định vào phân tích.

## 3. Cách phối hợp rule, LLM và bằng chứng

### 3.1. Đối soát và làm sạch bằng code

Pipeline lập danh mục nguồn và checksum; đối soát các hồ sơ trùng; giữ những phiên bản nội dung lâm sàng khác nhau thay vì chỉ lấy một bản dài nhất. Những xung đột về định danh, tuổi hoặc phép đo được ghi nhận để cách ly hay để thiếu theo quy tắc của từng biến.

Các thao tác như chuẩn hóa ngày tháng, xử lý giá trị số không hợp lệ, tính BMI khi đủ dữ liệu, tính thời gian nằm viện và liên kết các lần điều trị được thực hiện bằng code. LLM không tham gia khử trùng hoặc tính các đại lượng này.

Văn bản lâm sàng được chia thành các đoạn bằng chứng có `evidence_id`, trường nguồn và ngữ cảnh, ví dụ tiền sử cá nhân, gia đình, chẩn đoán vào viện, chẩn đoán cuối, hình ảnh học, lúc vào hoặc ra viện. Nội dung từ các phiên bản nguồn được bảo toàn khi có khác biệt.

### 3.2. Rule trích xuất trước

Rule kết hợp mã ICD, trường có cấu trúc và biểu thức nhận diện trong văn bản. Các bước xử lý ngữ cảnh gồm phủ định, nghi ngờ, tiền sử gia đình, tổn thương cũ, lần tái khám, dự phòng tái phát và điều trị dự kiến so với đã thực hiện.

Các trạng thái cơ bản được giữ riêng, chẳng hạn `Documented`, `Reported absent`, `Unknown`, `Conflicting`. Riêng điều trị còn phân biệt đã thực hiện/được kê, không thực hiện rõ ràng, kế hoạch/khuyến nghị và có nhắc nhưng chưa rõ đã thực hiện.

Thông tin không được ghi nhận không trở thành bằng chứng không có bệnh. Cụm mô tả chung như “khỏe mạnh” không được dùng để phủ định từng bệnh cụ thể.

### 3.3. Lựa chọn task LLM

Hàm `task_for()` trong [enrichment.py](../../src/bachmai_analysis/v2/enrichment.py) chỉ tạo task khi biến còn chưa được rule giải quyết và có tín hiệu văn bản liên quan. Ví dụ: tiền sử dài có nhắc đột quỵ và mốc thời gian; diễn biến bệnh chưa rõ cấp/cũ; hoặc có nhắc phục hồi chức năng nhưng chưa rõ đã thực hiện.

LLM nhận danh sách `requested_variables`, metadata tối thiểu của đợt điều trị và các đoạn bằng chứng lâm sàng được bảo toàn. Nó đọc ngữ cảnh toàn bộ các đoạn được cung cấp, nhưng chỉ trả lời những biến được yêu cầu. Một task có thể hỏi nhiều biến trong cùng một encounter.

| Nhóm biến | Rule/code thực hiện | LLM được dùng khi nào trong phiên bản hiện tại? |
|---|---|---|
| Trạng thái đột quỵ hiện tại: `acute_status` | Kết hợp ICD, chẩn đoán, dấu hiệu khởi phát, mô tả tổn thương và theo dõi | Khi trạng thái còn là chưa rõ thời điểm hoặc nghi ngờ/mâu thuẫn, đồng thời có diễn biến bệnh đủ nội dung để đọc |
| Tiền sử đột quỵ: `prior_stroke_status` | Tìm bằng chứng cá nhân, phân biệt đợt hiện tại, tổn thương cũ và tiền sử gia đình | Khi tiền sử còn chưa rõ nhưng có nhắc đột quỵ và tín hiệu về thời gian hoặc di chứng |
| Diễn đạt rõ tiên phát/tái phát: `explicit_first`, `explicit_recurrent` | Nhận diện diễn đạt cụ thể, loại ngữ cảnh dự phòng/nguy cơ | Khi nhóm đột quỵ còn chưa xác định và văn bản có diễn đạt liên quan; nhãn nhóm cuối vẫn do code tổng hợp |
| Sáu bệnh đồng mắc | ICD và văn bản về tăng huyết áp, đái tháo đường, rối loạn lipid, rung nhĩ, bệnh mạch vành, suy tim | Khi trạng thái bệnh còn `Unknown` và văn bản có khái niệm bệnh tương ứng |
| Hút thuốc, rượu | Phân biệt sử dụng, đã bỏ, không sử dụng được ghi rõ và chưa rõ | Khi rule chưa kết luận nhưng có từ ngữ liên quan |
| NIHSS vào viện, mRS trước bệnh/ra viện | Trích điểm nguyên, kiểm tra khoảng hợp lệ và thời điểm | Khi có điểm được ghi nhận, biến theo thời điểm còn thiếu và có tín hiệu thời điểm để LLM xem xét |
| IVT, EVT, phục hồi chức năng | Phân biệt đã thực hiện, phủ định, kế hoạch và chỉ nhắc tới | Khi có nhắc điều trị nhưng chưa rõ việc thực hiện |
| Tuổi, giới, BMI, chỉ số sinh tồn, ngày vào/ra viện | Chuẩn hóa và kiểm tra bằng code | Không gửi LLM để bổ sung các biến này |
| Thể đột quỵ, triệu chứng, GCS, xét nghiệm | ICD hoặc rule trích xuất theo định nghĩa hiện tại | Không có nhánh LLM bổ sung trực tiếp các biến này |
| Thuốc chống kết tập tiểu cầu, chống đông, statin; ghi nhận trầm cảm/lo âu/mệt mỏi | Rule nhận diện bằng chứng được ghi trong bệnh án | Không có nhánh LLM bổ sung trực tiếp các biến này |
| Ngày khởi phát và ngày đột quỵ trước đó | Rule giữ mức chính xác của ngày được ghi rõ | `previous_stroke_date` có trong bộ biến hỗ trợ của module, nhưng `task_for()` hiện chưa tạo yêu cầu LLM cho biến này; khoảng cách ngày vẫn dựa vào dữ liệu ngày do rule trích xuất |

Đây là **phạm vi khả năng được triển khai**, không có nghĩa LLM đã bổ sung thành công mọi nhóm biến trong bộ dữ liệu hiện tại. Số lượng thay đổi quan sát được nằm ở mục 7.

### 3.4. Đầu ra LLM và kiểm tra trước khi áp dụng

Mỗi kết luận gồm `variable`, `value`, `evidence_ids`. Schema hiện tại giới hạn tên biến, tập giá trị theo biến và ID bằng chứng được phép chọn; yêu cầu mỗi biến được hỏi xuất hiện đúng một lần. Nếu không đủ bằng chứng, mô hình trả lời `Unknown` rõ ràng.

Sau khi nhận phản hồi, code thực hiện:

1. Kiểm tra phản hồi đã kết thúc đầy đủ, JSON đúng schema, không thiếu hoặc lặp biến được hỏi.
2. Kiểm tra ID tồn tại, đúng khái niệm, chủ thể và ngữ cảnh cần phân tích. Bằng chứng gia đình, nghi ngờ hoặc kế hoạch không tự động trở thành bệnh cá nhân hay điều trị đã thực hiện.
3. Kiểm tra giá trị số xuất hiện trong bằng chứng, trong khoảng hợp lệ và có thời điểm phù hợp. Ví dụ, “mRS 2” trong chẩn đoán chưa đủ để gán là mRS ra viện.
4. Bổ sung giá trị có hỗ trợ vào biến còn chưa rõ. Giá trị rule đã được giải quyết hoặc phép đo có xung đột không bị âm thầm ghi đè; các bất đồng được đưa vào dữ liệu rà soát.
5. Lưu biến được bổ sung, bằng chứng, phương pháp và lý do cần rà soát; tính lại các biến dẫn xuất, nhóm tiên phát/tái phát và tập phân tích.

Kiểm tra bằng chứng là các ràng buộc cơ học và ngữ cảnh được lập trình. Chúng hỗ trợ truy vết và giảm lỗi, chưa thay thế đánh giá lâm sàng độc lập. Rule cũng có thể sai; LLM chọn lọc chưa phải một vòng kiểm tra toàn bộ kết luận của rule.

## 4. Các bảng chính được xây dựng như thế nào?

### Table 1. Baseline characteristics and vascular risk factors

**Câu hỏi:** Bệnh nhân trong tập phân tích có đặc điểm gì? Các yếu tố nguy cơ được ghi nhận ra sao giữa nhóm tiên phát, tái phát và chưa xác định?

- **Rule/code:** xử lý tuổi, giới, BMI, mã bệnh và bằng chứng tiền sử; chọn một đợt chỉ số trên mỗi bệnh nhân; dựng ba nhóm phân tích.
- **LLM:** hỗ trợ các biến tiền sử, diễn đạt tiên phát/tái phát, sáu bệnh đồng mắc, hút thuốc/rượu còn chưa rõ và đủ điều kiện tạo task.
- **Cách dùng kết quả:** code kết hợp trạng thái đợt cấp, tiền sử và diễn đạt rõ để xác định nhóm. Lần vào viện sớm nhất được thu thập không tự động là tiên phát; thiếu tiền sử giữ nhóm chưa xác định.
- **Thống kê:** tuổi và BMI báo cáo mean (SD), kèm số có dữ liệu; bệnh đồng mắc/hành vi báo cáo số được ghi nhận trên toàn bộ bệnh nhân trong nhóm, kèm số chưa rõ. Tỷ lệ nữ sử dụng mẫu số biết giới.

Nếu LLM làm thay đổi trạng thái đợt cấp, bệnh nhân có thể được đưa vào tập chỉ số hoặc chuyển sang một đợt chỉ số khác. Do đó, cả các biến không được LLM bổ sung cũng có thể thay đổi thống kê tổng hợp.

### Table 2. Clinical presentation, severity and management

**Câu hỏi:** Thể đột quỵ, biểu hiện, mức độ nặng và điều trị được ghi nhận như thế nào?

- **Rule/code:** xác định thể đột quỵ từ ICD; nhận diện yếu/liệt, rối loạn ngôn ngữ, nuốt và ý thức; trích GCS, NIHSS, mRS, huyết áp và bằng chứng điều trị.
- **LLM:** hỗ trợ trạng thái đợt cấp khi chọn tập phân tích; đọc các trường hợp NIHSS/mRS cần làm rõ thời điểm; phân biệt IVT/EVT đã thực hiện với kế hoạch hoặc chỉ nhắc tới.
- **Cách dùng kết quả:** điểm không xác định được thời điểm vẫn được giữ riêng ở biến ghi nhận/không rõ thời điểm. GCS và triệu chứng trong bảng hiện do rule xử lý. LLM không tự chấm thang điểm từ một mô tả triệu chứng không đầy đủ.
- **Thống kê:** thể bệnh và triệu chứng dùng `n/N (%)`; điểm số và huyết áp dùng median [Q1, Q3], kèm số có dữ liệu. Mẫu số IVT/EVT là nhóm nhồi máu não trong tập phân tích.

Các số IVT/EVT là ghi nhận thực hiện điều trị; pipeline chưa thẩm định đầy đủ điều kiện chỉ định, cửa sổ thời gian hay nơi thực hiện để diễn giải thành tỷ lệ điều trị theo tiêu chuẩn đủ điều kiện.

### Table 3. In-hospital outcomes

**Câu hỏi:** Thời gian nằm viện, tình trạng ra viện và chức năng được ghi nhận ra sao?

- **Rule/code:** tính thời gian từ vào viện đến ra viện; xử lý ngày không hợp lệ; chuẩn hóa tình trạng ra viện/chuyển viện/tử vong được ghi nhận.
- **LLM:** chỉ hỗ trợ mRS ra viện khi biến này được tạo task và bằng chứng có điểm số cùng thời điểm đủ rõ. Không dùng LLM để suy đoán tử vong sau chuyển viện hoặc xuất viện.
- **Cách dùng kết quả:** xin ra viện do tiên lượng nặng và chuyển viện được giữ là những tình trạng riêng, không mặc nhiên quy thành tử vong.
- **Thống kê:** thời gian nằm viện và mRS ra viện dùng median [Q1, Q3], kèm số có dữ liệu; tình trạng kết thúc điều trị dùng `n/N (%)`.

### Table 4. Vascular risk factor profiles by sex and age

**Câu hỏi:** Mức ghi nhận yếu tố nguy cơ phân bố như thế nào theo giới và nhóm tuổi?

- **Rule/code:** xác định giới, tuổi; chia các nhóm `<50`, `50–64`, `65–79`, `80+` và chưa rõ; tạo riêng hai cách phân tầng theo giới và theo tuổi.
- **LLM:** ảnh hưởng gián tiếp thông qua các biến yếu tố nguy cơ được chấp nhận và việc chọn bệnh nhân/đợt chỉ số. Không có một lần gọi LLM riêng để tính Table 4.
- **Cách dùng kết quả:** cùng một bộ biến đã trích xuất được tái sử dụng để lập các hồ sơ phân tầng. Mỗi ô có số ghi nhận, mẫu số của nhóm và số chưa rõ.
- **Thống kê:** mô tả `n/N (%)` trong từng nhóm. Phụ lục hiện có so sánh nữ–nam cho một số biến; bảng theo nhóm tuổi hiện là mô tả, chưa có bộ kiểm định so sánh tất cả nhóm tuổi.

Đây là khác biệt về ghi nhận trong mẫu bệnh viện. Phân bố tuổi, cách chọn mẫu và mức thiếu dữ liệu có thể ảnh hưởng kết quả; pipeline không kết luận quan hệ nhân quả.

### Table 5. Documented recurrence and subsequent hospital contacts

**Câu hỏi:** Có bằng chứng tái phát ở đợt chỉ số không? Sau đó có đợt đột quỵ mới hoặc lần nội trú tiếp theo nào được ghi nhận? Khoảng cách thời gian là bao nhiêu khi có đủ mốc?

Ba nội dung được giữ riêng:

| Nội dung | Rule/code thực hiện | Vai trò LLM và cách áp dụng |
|---|---|---|
| Tiên phát/tái phát ở đợt chỉ số | Kết hợp đợt cấp, tiền sử và diễn đạt rõ; giữ nhóm chưa xác định; tính tỷ phần được ghi nhận và khoảng nhạy cảm cho nhóm chưa rõ | Có thể bổ sung tiền sử hoặc diễn đạt rõ tiên phát/tái phát; nhóm cuối do code xác định |
| Đợt đột quỵ mới sau chỉ số | Đòi hỏi đợt cấp có hỗ trợ, diễn đạt tái phát thực sự và ngày khởi phát chính xác mới khác đợt trước; nhận diện nội dung cùng khởi phát/điều trị tiếp diễn | Nhãn đợt cấp và diễn đạt tái phát có thể được bổ sung; tiêu chí kết hợp và ngày khởi phát vẫn do code xử lý |
| Lần nội trú tiếp theo | Tìm liên hệ nội trú sau ra viện, xử lý cùng khởi phát/chồng thời gian rõ ràng và tính khoảng cách ngày | LLM có thể ảnh hưởng phân loại đợt điều trị; không tự liên kết bệnh nhân hoặc tính ngày |

- Khoảng cách đột quỵ mới sử dụng **ngày khởi phát đến ngày khởi phát** khi đủ dữ liệu.
- Khoảng cách tới lần nội trú tiếp theo sử dụng **ngày ra viện đến lần vào viện tiếp theo**.
- Không dùng một ngưỡng cố định như 28 ngày để tự xác nhận tái phát.
- Các lần liên hệ nghi liên quan đột quỵ nhưng chưa đủ bằng chứng đợt mới được báo cáo riêng.
- Ngày tương đối hoặc chỉ biết năm/tháng không được nâng thành ngày chính xác để tính khoảng cách.

Số đợt mới và lần trở lại phản ánh phần hồ sơ được thu thập. Thiếu hồ sơ sau đó không chứng minh không tái phát. Phiên bản hiện tại không tính nguy cơ tái phát quần thể, Kaplan–Meier hoặc nguy cơ tái nhập viện với giả định theo dõi đầy đủ.

## 5. Phương pháp thống kê và dữ liệu thiếu

Phần tính toán nằm trong [tables.py](../../src/bachmai_analysis/v2/tables.py), sử dụng các hàm thống kê dùng chung. LLM không chọn kiểm định hay tự tính số liệu trong report.

| Thành phần | Cách triển khai hiện tại |
|---|---|
| Biến liên tục/thứ bậc | Tuổi và BMI: mean (SD). Các biến số khác trong bảng hiện tại, điểm số, xét nghiệm và khoảng thời gian: median [Q1, Q3], kèm `n` có dữ liệu |
| Biến phân loại | `n/N (%)`, báo cáo thêm số chưa rõ; mẫu số phụ thuộc định nghĩa biến và nhóm |
| Khoảng tin cậy tỷ phần | Wilson 95% khi báo cáo |
| Chênh lệch tỷ phần | Chênh lệch điểm phần trăm, khoảng tin cậy Newcombe từ các khoảng Wilson |
| Kiểm định phân loại | Fisher khi có tần số kỳ vọng dưới 5; ngược lại Pearson chi-square; xử lý riêng biến hằng |
| So sánh tuổi | Welch t-test và khoảng tin cậy chênh lệch trung bình |
| So sánh thời gian nằm viện và NIHSS vào viện | Mann–Whitney cho phân bố; bootstrap theo bệnh nhân cho khoảng tin cậy chênh lệch trung vị |
| So sánh hiện được lập trình | Tiên phát–tái phát và nữ–nam; bệnh đồng mắc có phân tích mức ghi nhận trên cả nhóm và phân tích phụ trên tập được đánh giá rõ |
| Điều kiện kiểm định | Ít nhất 20 bệnh nhân/quan sát trong mỗi nhóm tương ứng; khi thiếu điều kiện báo cáo không kiểm định |
| Nhiều phép kiểm định | Benjamini–Hochberg trong từng tương phản và họ phép kiểm định |

`Unknown`, mâu thuẫn và số thiếu được giữ riêng. Mẫu số bệnh đồng mắc/hành vi thường là toàn nhóm, nên tỷ lệ được mô tả là **mức ghi nhận**; giới sử dụng tập biết giới và IVT/EVT sử dụng nhóm nhồi máu não. Các khoảng nhạy cảm giả định toàn bộ nhóm chưa rõ là tiên phát hoặc tái phát không phải khoảng tin cậy.

Các đoạn nhận xét số liệu trong HTML và file diễn giải được sinh từ code dựa trên kết quả tính toán. Các tương phản là phân tích thăm dò chưa điều chỉnh yếu tố nhiễu.

## 6. Phụ lục và biểu đồ

| Phụ lục | Nội dung và cách xử lý | Vai trò LLM |
|---|---|---|
| S1. History-only patients | Mô tả người từng/có đột quỵ nhưng chưa thu được đợt nội trú cấp đủ hỗ trợ; thêm chức năng/chăm sóc được ghi nhận | Có thể thay đổi thành viên nhóm và một số biến qua bước bổ sung chung |
| S2. Variable availability | Đếm số có dữ liệu, chưa rõ và mẫu số theo bảng/nhóm | Code tính lại từ bộ biến cuối |
| S3. Cohort sensitivity | Đối chiếu tập chỉ số cấp có hỗ trợ, tập nội trú có mã đột quỵ rộng hơn, tập từng/có đột quỵ và nhóm chỉ có tiền sử | Có thể ảnh hưởng nhãn và đợt được chọn; tiêu chí chọn tập do code |
| S4. Laboratory values | Rule nhận diện xét nghiệm, đơn vị và giá trị; tóm tắt giá trị được ghi nhận, chưa xác minh đồng nhất thời điểm lấy mẫu | Không trích xuất xét nghiệm bằng LLM trong phiên bản hiện tại |
| S5. Rehabilitation and secondary prevention | Phân biệt ghi nhận phục hồi chức năng, chống kết tập tiểu cầu, chống đông và statin | LLM chỉ bổ sung phục hồi chức năng trong nhóm này; các nhóm thuốc vẫn do rule |
| S6. Exploratory comparisons | Các kiểm định, hiệu số, khoảng tin cậy và điều chỉnh nhiều phép thử như mục 5 | Code thực hiện toàn bộ thống kê |
| S7. Acute status by delivery | Đếm trạng thái đột quỵ theo đợt nguồn chính của hồ sơ | Dùng nhãn cuối sau bổ sung, nhóm và đếm bằng code |
| S8. Questionnaire-related documentation | Rule tìm ghi nhận trầm cảm, lo âu và mệt mỏi trong bệnh án | Không có task LLM riêng cho nhóm này; không dựng điểm thang đo từ triệu chứng |
| S9. Condition co-documentation | Đếm các cặp bệnh đồng mắc cùng được ghi nhận và số thiếu thành phần | Dùng bộ biến cuối; phép ghép cặp và tính tỷ phần do code |

Các phụ lục trên không thay thế dữ liệu trả lời questionnaire. Chưa có cơ sở để tính các thang đo chất lượng sống, mệt mỏi, trầm cảm hoặc mức sử dụng dịch vụ 12 tháng khi thiếu câu trả lời và theo dõi tương ứng.

Bốn hình hiện có được tạo bằng code, nhãn và chú thích tiếng Anh:

1. `figure_1_cohort_flow`: luồng chọn tập phân tích.
2. `figure_2_risk_profiles`: mức ghi nhận yếu tố nguy cơ theo giới.
3. `figure_3_length_of_stay`: phân bố thời gian nằm viện theo thể đột quỵ.
4. `figure_4_observed_intervals`: các khoảng thời gian đột quỵ/nhập viện quan sát được; nhóm có quá ít cặp ngày được trình bày dưới dạng thông tin từng cặp thay vì suy diễn phân bố.

## 7. Thực nghiệm trên dataset Bạch Mai

### 7.1. Cấu hình mô hình và cơ chế chạy

Checkpoint dùng trong thực nghiệm là **Qwen3.5-35B-A3B-GPTQ-Int4**, được serving cục bộ qua vLLM với tên phục vụ `qwen3.5-35b-a3b`. Context được cấu hình 32.768 token, tối đa hai request đồng thời. Thông tin này mô tả triển khai thực nghiệm; các bước phân tích trong sơ đồ không phụ thuộc tên mô hình.

Cache hiện tại được tạo qua nhiều cấu hình, không phải toàn bộ 3.047 task đều được chạy lại bằng mặc định mới:

| Configuration of completed tasks | Tasks | Thinking | Max output tokens | Separate thinking budget | Temperature | Top-p | Presence penalty |
|---|---:|---|---:|---:|---:|---:|---:|
| Initial configuration retained | 2,891 | Enabled | 12,288 | Not configured | 0.6 | 0.95 | 0.0 |
| Larger-budget recovery retained | 140 | Enabled | 24,576 | Not configured | 0.6 | 0.95 | 0.0 |
| Bounded-thinking recovery retained | 13 | Enabled | 12,288 | 8,192 | 1.0 | 0.95 | 1.5 |
| Strict direct-JSON recovery retained | 3 | Disabled | 8,192 | Not applicable | 0.7 | 0.8 | 1.5 |

Seed sinh được lưu trong cấu hình cache là `20261104`; seed thống kê của report là `20261019`, với 500 lần bootstrap. Mỗi kết quả giữ cấu hình sinh riêng để truy vết; seed không phải bằng chứng mô hình luôn sinh giống hệt trong mọi điều kiện serving.

**Mặc định tool hiện hành** dùng ngân sách thinking 8.192 trong tổng đầu ra 12.288 token và schema yêu cầu đủ biến. Khi có lỗi phản hồi kỹ thuật đủ điều kiện, tool có tối đa một bước sinh JSON trực tiếp với ngân sách 8.192 token. Tool không sửa nội dung JSON đã sinh hoặc điền kết luận giả để đánh dấu hoàn tất.

Ngân sách đầu ra được điều chỉnh theo context còn lại mà không cắt bằng chứng. Lỗi HTTP tạm thời có retry giới hạn và backoff; lỗi xác thực không được giải quyết bằng việc đổi chế độ sinh. Các phản hồi thiếu/trùng biến được lưu bản gốc trước khi đánh dấu cần sinh lại. Cache có khóa ghi, hỗ trợ chạy tiếp và giữ lịch sử các lần thất bại.

Nếu vẫn chưa hoàn tất, lệnh enrichment thoát với mã lỗi. Tạo report kết hợp mặc định yêu cầu đủ task; `--allow-partial-llm` chỉ là tùy chọn chủ động cho phân tích thử nghiệm chưa đầy đủ.

### 7.2. Quy mô xử lý và kết quả đối chiếu

Số liệu dưới đây lấy từ [summary.json](../../results/bachmai_dataset_paper_enriched/summary.json), [kiểm tra hoàn tất](../../results/bachmai_dataset_paper_enriched/audit/llm_completion_status.json) và các bảng so sánh của snapshot thực nghiệm.

| Processing metric | Result |
|---|---:|
| Deidentified JSON files | 14,787 |
| Source JSON objects | 15,684 |
| Reconciled encounters | 12,013 |
| Patients represented | 7,023 |
| Selective LLM tasks | 3,047 |
| Completed tasks | 3,047 |
| Failed / pending tasks | 0 / 0 |
| Encounters with accepted LLM additions | 2,127 |
| Claims withheld by current validation | 100 |
| Software tests passed in the recorded verification | 122 |
| Physician adjudication completed | No |

Một task tương ứng một encounter được chọn và có thể hỏi nhiều biến; số task không phải số bệnh nhân hay số lần gọi API qua tất cả các lần thử. Chạy tạo report nhập kết quả cache, không gọi thêm mô hình.

| Analysis result | Rules only | Rules + selective LLM |
|---|---:|---:|
| Supported acute inpatient index patients | 4,687 | 5,299 |
| Index episodes with supported recurrent status | 870 | 1,138 |
| Explicit first-ever status | 4 | 4 |
| Undetermined index recurrence status | 3,813 | 4,157 |
| Next observed inpatient contacts | 500 | 573 |
| Patients with strictly supported distinct subsequent stroke | 1 | 1 |

Trên cùng 12.013 encounter, các thay đổi đáng chú ý gồm 1.007 giá trị `acute_status`, 551 giá trị `prior_stroke_status`, 630 giá trị phục hồi chức năng, 32 giá trị IVT và 16 giá trị EVT. Sau kiểm tra thời điểm, chỉ có một giá trị NIHSS vào viện được bổ sung; mRS trước bệnh và mRS ra viện không có thay đổi được áp dụng.

Tập chỉ số có thêm 612 bệnh nhân và 18 bệnh nhân được chọn một đợt chỉ số khác. Vì vậy, thay đổi số lượng bệnh đồng mắc hoặc kết quả điều trị có thể đến từ thay đổi tập mẫu. Ví dụ, số ghi nhận tăng huyết áp trong tập chỉ số tăng từ 3.519 lên 3.971 dù không có giá trị `status_hypertension` nào được LLM thay đổi trên cùng các encounter.

Việc còn rất ít trường hợp tiên phát rõ ràng và nhiều trường hợp chưa xác định cho thấy giới hạn của thông tin thu thập. Hoàn tất request, kiểm thử phần mềm và tăng số biến trích xuất không chứng minh nhãn lâm sàng chính xác hơn. Cần thẩm định cả các trường hợp được rule giải quyết và các trường hợp được LLM bổ sung trước khi chốt số liệu cho paper.

## 8. Tái chạy và tiếp nhận dữ liệu mới

Ví dụ dưới đây tạo một phiên bản kết quả riêng, sử dụng cùng tập JSON nguồn và giữ bản rule làm mốc đối chiếu. Chạy từ thư mục gốc repository:

```bash
conda activate mimiciv

# 1. Reconcile sources, run rules and create the current task list.
python tools/analyze_bachmai_dataset.py \
  --source-root data/raw/BachMai \
  --output-dir results/bachmai_20261112/rules

# 2. Run selective extraction and reuse compatible completed cache entries.
python tools/enrich_bachmai_dataset.py \
  --tasks results/bachmai_20261112/rules/restricted/llm_tasks.jsonl \
  --cache-dir results/bachmai_selective_llm_cache \
  --retry-failed

# 3. Check completion for this task list without calling the model.
python tools/enrich_bachmai_dataset.py \
  --tasks results/bachmai_20261112/rules/restricted/llm_tasks.jsonl \
  --cache-dir results/bachmai_selective_llm_cache \
  --status

# 4. Build the enriched report and compare with the matching rules baseline.
python tools/analyze_bachmai_dataset.py \
  --source-root data/raw/BachMai \
  --llm-cache results/bachmai_selective_llm_cache \
  --baseline-dir results/bachmai_20261112/rules \
  --output-dir results/bachmai_20261112/enriched
```

Đổi tên thư mục phiên bản khi có đợt phân tích mới. Dùng đúng task list được tạo ở bước 1; không dùng lại task list cũ sau khi bổ sung JSON.

- Với dữ liệu bổ sung trong các thư mục nguồn đã được nhận diện, chạy lại bước rule để đối soát trên toàn bộ tập hiện tại. Hồ sơ không đổi và cache tương thích được tái sử dụng; hồ sơ mới hoặc nội dung thay đổi có thể phát sinh task mới.
- Thư mục nguồn hiện được khai báo cố định cho BN1–BN4. Thêm BN5 cần đăng ký nguồn và xác nhận phạm vi lâm sàng; giả định bác sĩ xác nhận người từng/có đột quỵ ở BN1–BN3 không tự áp dụng cho đợt mới.
- Cùng schema JSON chưa đủ bảo đảm cùng ngữ nghĩa trường, tính ổn định định danh, chính sách khử định danh hoặc cách chọn bệnh nhân. Các yếu tố này cần được đối chiếu khi chuyển nguồn.
- Nếu thay đổi prompt/schema hoặc thử mô hình khác, tạo cache riêng cho phiên bản/thí nghiệm. Pipeline kiểm tra tương thích dữ liệu và protocol; cache đang có không phải cách buộc chạy lại toàn bộ bằng mô hình mới.
- Bản enriched phải dùng cùng dữ liệu nguồn và phiên bản logic trích xuất/chọn tập với bản rule để so sánh có ý nghĩa.

## 9. Truy vết đầu ra và liên hệ với code

| Thành phần | Vai trò |
|---|---|
| [sources.py](../../src/bachmai_analysis/v2/sources.py) | Danh mục nguồn, checksum, đối soát phiên bản và đoạn bằng chứng |
| [rules.py](../../src/bachmai_analysis/v2/rules.py) | Trích xuất và phân loại cơ sở bằng rule |
| [enrichment.py](../../src/bachmai_analysis/v2/enrichment.py) | Chọn task, schema, gọi LLM, kiểm tra kết luận, cache và recovery |
| [timeline.py](../../src/bachmai_analysis/v2/timeline.py) | Tập bệnh nhân, đợt chỉ số và các lần liên hệ/biến cố quan sát được |
| [tables.py](../../src/bachmai_analysis/v2/tables.py) | Định nghĩa bảng, mẫu số, thống kê và các tương phản được triển khai |
| [report.py](../../src/bachmai_analysis/v2/report.py) | Hình, bảng xuất bản, HTML và diễn giải từ số liệu |
| [pipeline.py](../../src/bachmai_analysis/v2/pipeline.py) | Điều phối, kiểm tra toàn vẹn và so sánh hai chế độ |

Các artifact chính trong thư mục kết quả:

- `report.html`, `appendix.html`, `methods.html`: báo cáo tiếng Anh, bảng chính, phụ lục và phương pháp.
- `figures/`, `tables/`: hình PNG/PDF/SVG và bảng CSV/HTML; các bảng chính có thêm bản PNG/PDF/LaTeX khi xuất đầy đủ.
- `insights_vi.txt`: diễn giải số liệu bằng tiếng Việt.
- `tables/rules_vs_enriched_changes.csv`: số giá trị encounter thay đổi theo biến.
- `tables/rules_vs_enriched_index_cohort.csv`: thay đổi thành viên và đợt chỉ số của tập phân tích.
- `restricted/segments.jsonl.gz`, `restricted/evidence.jsonl.gz`, `restricted/source_linkage.csv`: liên hệ biến → đoạn bằng chứng → nguồn JSON.
- `restricted/clinical_review_queue.csv`, `restricted/clinical_review_sample.csv`: dữ liệu phục vụ bác sĩ rà soát; mẫu hiện tại được phân tầng theo trạng thái đợt cấp, nhóm tiên phát/tái phát và đợt nguồn chính.
- `validation.json`, `run_manifest.json`, `audit/`: kiểm tra mẫu số, bất biến, checksum, phiên bản code và trạng thái xử lý. Một số gói rà soát phục hồi trong snapshot thực nghiệm được tạo khi kiểm tra, không phải đầu ra bắt buộc của mọi lần chạy pipeline.

Các file trong `restricted/` chứa dữ liệu mức hồ sơ và bằng chứng lâm sàng, phục vụ làm việc nội bộ. Bảng/hình tổng hợp là đầu ra hướng tới paper.

Bộ báo cáo thực nghiệm hiện có: [rules-only report](../../results/bachmai_dataset_paper_rules/report.html), [LLM-supported report](../../results/bachmai_dataset_paper_enriched/report.html), [final checks](../../results/bachmai_dataset_paper_enriched/audit/final_checks.json).
