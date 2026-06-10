Dưới đây là bản viết lại **cực kỳ chi tiết phần Phương pháp (Method/Pipeline)** của cả 3 bài báo. Tôi sẽ dùng cách giải thích bóc tách từng chiều ma trận, từng phép toán nhâ/cộng, kết hợp với một **ví dụ bệnh nhân cụ thể xuyên suốt** để bạn hiểu chính xác dữ liệu "chảy" qua các lớp mạng neural như thế nào.

---

# BÀI 1: MOTOR - A TIME-TO-EVENT FOUNDATION MODEL

## 4. Phương pháp (Giải phẫu chi tiết Step-by-Step Pipeline)

**Ví dụ xuyên suốt:** Bệnh nhân A có lịch sử khám bệnh gồm **$S = 100$ sự kiện** (từ lúc sinh ra đến hiện tại). Mô hình cấu hình không gian ẩn **$d = 768$**. Tương lai dự đoán được băm thành **$P = 16$ khúc thời gian**. Mô hình phải dự đoán rủi ro cho **$K = 8,192$ loại bệnh** cùng lúc.

### Bước 1: Nhúng dữ liệu đầu vào (Input Embedding)
*   **Dữ liệu thô:** Chuỗi 100 sự kiện, mỗi sự kiện gồm [Mã_Bệnh, Số_ngày_tuổi]. VD sự kiện thứ 50: `[Mã_I10 (Cao huyết áp), 20000 ngày tuổi]`.
*   **Biến đổi:** 
    *   Mã bệnh chui qua Embedding Table thành 1 vector 768 chiều.
    *   Số ngày tuổi (20000) được nhúng bằng hàm lượng giác **Rotary Position Embedding (RoPE)**. Nhờ RoPE, mô hình hiểu khoảng cách giữa ngày 20000 và 20100 là 100 ngày, thay vì chỉ là "bước thứ 50" và "bước thứ 51".
*   **Format Output:** Ma trận `X` có kích thước **`[1, 100, 768]`** (1 bệnh nhân, 100 sự kiện, vector 768).

### Bước 2: Khối não Transformer (Contextualization)
*   **Biến đổi:** Ma trận `X` đi qua các lớp Transformer Encoder. 
    *   Điểm mấu chốt là **Causal Masking (Mặt nạ nhân quả)**: Khi Transformer xử lý đến sự kiện thứ 50, nó bị che mắt hoàn toàn, không được phép lấy thông tin từ sự kiện 51 đến 100.
*   **Format Output:** Ma trận `R` có kích thước **`[1, 100, 768]`**.
    *   *Ý nghĩa:* Hãy bốc ra hàng thứ 50: `R[0, 50, :]`. Cục vector 768 chiều này không chỉ là "Cao huyết áp" nữa, nó đã **nén toàn bộ lịch sử 50 sự kiện đầu tiên** của bệnh nhân A.

### Bước 3: Tối ưu hóa Piecewise Exponential (Bí quyết scale khổng lồ)
Nếu từ `[1, 100, 768]` mà dùng một mạng Neural khổng lồ (Full-rank) để bung ra dự đoán cho 16 khúc thời gian $\times$ 8192 bệnh, thì GPU sẽ nổ RAM (tràn bộ nhớ). Tác giả dùng thủ thuật **Low-rank Linear Mapping**:

*   **Pha 3.1 (Tạo ma trận trạng thái theo thời gian):** Ánh xạ ma trận `R` sang một ma trận `M` kích thước **`[1, 100, 16, 256]`**.
    *   *Ý nghĩa:* Tại sự kiện 50, ta có 16 vector (mỗi vector 256 chiều) đại diện cho "Trạng thái cơ thể" của ông A trong 16 khúc thời gian ở tương lai.
*   **Pha 3.2 (Tạo ma trận Bản chất bệnh tật):** Mô hình học một ma trận $\beta$ kích thước **`[256, 8192]`**.
    *   *Ý nghĩa:* Mỗi cột là 1 vector 256 chiều quy định "bản chất sinh học" của 1 trong 8192 loại bệnh. Vectơ này **không thay đổi theo thời gian** (vì mỡ máu sinh ra nhồi máu cơ tim là quy luật muôn đời).
*   **Pha 3.3 (Nhân ma trận tính Rủi ro - Hazard Rate):**
    *   Nhân ma trận `M` với $\beta$: `[1, 100, 16, 256] x [256, 8192]`.
    *   **Format Output ($\lambda$):** Tensor Rủi ro cực lớn kích thước **`[1, 100, 16, 8192]`**.
    *   *Ý nghĩa:* Ô `[0, 50, 0, 12]` chứa đúng 1 con số: Rủi ro ông A (sau khi khám xong sự kiện 50) bị mắc bệnh số 12 (Đột quỵ) trong khúc thời gian tương lai số 0 (30 ngày tới).

### Bước 4: Tính Loss Function (Xử lý Censoring)
Hàm loss của mô hình Piecewise Exponential cực kỳ đặc biệt, nó xử lý triệt để việc mất dấu bệnh nhân (Censoring). Công thức chứa 2 vế: $\lambda \exp(-\lambda U)$ và $\exp(-\lambda U)$.
*   **Trường hợp 1 (Có bệnh - Uncensored):** Ông A thực sự bị đột quỵ. Loss sẽ dùng vế 1. Nó ép Gradient sao cho con số $\lambda$ ở Bước 3 **phải tăng lên thật cao**.
*   **Trường hợp 2 (Mất dấu - Censored):** Ông A chuyển viện, không biết sau này thế nào. Loss sẽ dùng vế 2 (chính là xác suất sống sót). Nó ép Gradient sao cho con số $\lambda$ **phải nằm ở mức thấp** (giữ rủi ro ở mức an toàn trong thời gian còn theo dõi được).

### Bước 5: Fine-tuning bằng Linear Probe
Sau khi Pretrain trên 55 triệu bệnh nhân, ma trận `R` được học cực kỳ hoàn hảo. Khi bệnh viện của bạn cần dự đoán bệnh "Ung thư gan" (chưa từng có trong 8192 bệnh kia). 
*   Đóng băng toàn bộ Transformer (Ma trận `R` không đổi).
*   Khởi tạo đúng 1 vector $\beta_{mới}$ kích thước `[256, 1]`.
*   Cho mô hình nhân `M` với $\beta_{mới}$ và chỉ cập nhật (gradient descent) đúng cái vector bé tí xíu này. Quá trình train diễn ra trong vài giây đến vài phút nhưng độ chính xác lại đạt SOTA.

---
---

# BÀI 2: GT-BEHRT - GRAPH TRANSFORMERS ON EHRs

## 4. Phương pháp (Giải phẫu chi tiết Step-by-Step Pipeline)

**Ví dụ xuyên suốt:** Bệnh nhân B có tổng cộng **$T = 10$ lần khám bệnh**. Chúng ta xét lần khám thứ nhất ($t=1$), hôm đó ông B bị chẩn đoán **$5$ mã bệnh/thuốc**. Mô hình cấu hình vector chiều **$d = 108$**.

### Bước 1: Xây dựng Đồ thị cho 1 lần khám (Graph Construction)
*   **Dữ liệu thô (Lần khám 1):** 5 ID mã bệnh (VD: Ho, Sốt, Kháng sinh...). Ngữ cảnh: Khám Nội trú (`Type`), vị trí lần khám số 1 (`Pos`), 45 tuổi (`Age`), ngày 120 trong năm (`Day`).
*   **Biến đổi thành Node:** Nhúng 5 mã bệnh thành 5 vector kích thước `[5, 108]`. 
*   **Tuyệt chiêu Node Ảo (`<VST>`):** Tác giả nhét thêm 1 Node ảo (Virtual Token) vào đồ thị. Tổng cộng có **6 Node** `[6, 108]`. Node ảo này được nối cạnh với tất cả 5 Node mã bệnh kia.
*   **Ma trận Cạnh (Edges):** Mô hình cũng dùng vector 108 chiều để biểu diễn mối quan hệ giữa các Node (VD: cạnh nối giữa 'Ho' và '<VST>'). Ma trận Cạnh $E$ có kích thước **`[6, 6, 108]`**.

### Bước 2: Graph Transformer (Nhồi thông tin vào Node Ảo)
*   **Biến đổi:** Cục Graph (Gồm Node `[6, 108]` và Edge `[6, 6, 108]`) đi qua các lớp Graph Transformer.
    *   Cơ chế Message Passing: Node 'Ho' sẽ gửi thông tin cho Node 'Kháng sinh' thông qua cái Cạnh nối giữa chúng. Tất cả 5 Node bệnh đều rào rạt gửi thông tin vào cho cái Node ảo `<VST>`.
*   **Bốc lọc dữ liệu:** Mặc dù đầu ra của Graph Transformer vẫn là 6 Node `[6, 108]`, ta **vứt bỏ 5 Node bệnh đi**, CHỈ GIỮ LẠI vector của Node ảo `<VST>`. Đặt tên nó là $g_1$.
*   **Format Output:** Vector $g_1$ kích thước **`[1, 108]`**. 
    *   *Ý nghĩa:* Toàn bộ sự phức tạp, tương tác chéo giữa 5 loại thuốc/bệnh trong ngày hôm đó đã bị nén chặt vào đúng 1 vector $g_1$. Nó đóng vai trò như "Người phát ngôn" cho lần khám thứ 1.

### Bước 3: Đóng gói Visit Embedding
*   **Biến đổi:** Nhúng 4 giá trị ngữ cảnh (`Pos, Type, Age, Day`) thành 4 vector, mỗi cái `[1, 108]`.
*   Ghép (Concat) 4 vector ngữ cảnh này với $g_1$: Ta được một vector dài ngoằng kích thước `[1, 540]`.
*   Cho qua một lớp Linear để ép kích thước về lại `108`. Ta được vector $v_1$.
*   **Format Output:** Vector $v_1$ kích thước **`[1, 108]`** chính là **Visit Embedding** hoàn chỉnh của lần khám số 1.
*   *Lặp lại:* Làm tương tự cho 9 lần khám còn lại, ta thu được 10 vector $v_1, v_2, ..., v_{10}$.

### Bước 4: Temporal BERT (Mạng Transformer thời gian)
*   **Input của BERT:** Ghép 10 vector $v_t$ lại với nhau. Gắn thêm token `<CLS>` vào đầu hàng.
*   **Format Input:** Chuỗi kích thước **`[11, 108]`**. 
    *   *Lưu ý:* Đây là điểm ăn tiền nhất của paper. Nếu dùng các mô hình cũ, họ sẽ ghép nối tiếp toàn bộ mã bệnh của 10 lần khám lại, chuỗi input có thể dài tới `[1000, 108]`. Chạy ma trận Attention cho chuỗi độ dài 1000 sẽ tốn RAM gấp $1000^2$ (hàng triệu phép tính), trong khi GT-BEHRT chỉ tốn $11^2 = 121$ phép tính.
*   **Biến đổi:** Chuỗi `[11, 108]` đi xuyên qua mạng BERT tiêu chuẩn. BERT lúc này tha hồ "thảnh thơi" nhìn dọc theo trục thời gian xem lần khám 1 liên quan gì đến lần khám 10.
*   **Format Output:** Lấy vector tại vị trí `<CLS>` ở lớp cuối cùng, kích thước **`[1, 108]`**.

### Bước 5: Dự đoán (Prediction)
*   Nhân vector `<CLS> [1, 108]` với 1 lớp Linear Classifier `[108, 1]`.
*   Đưa qua hàm Sigmoid. 
*   **Format Output Cuối cùng:** 1 con số (VD: `0.85`), tức là 85% nguy cơ bệnh nhân này sẽ tử vong hoặc suy tim trong tương lai.

---
---

# BÀI 3: KEDGN - KNOWLEDGE-EMPOWERED DYNAMIC GRAPH NETWORK

## 4. Phương pháp (Giải phẫu chi tiết Step-by-Step Pipeline)

**Ví dụ xuyên suốt:** Bệnh nhân C đang nằm ICU. Bác sĩ chỉ định đo **$V = 36$ biến số** (Nhịp tim, Máu, Oxy...). Bệnh nhân nằm 2 ngày, lấy mẫu ở **$T = 50$ mốc thời gian** (lấy mẫu cực kỳ lộn xộn, lúc đo cái này, lúc đo cái kia). Trạng thái ẩn của mạng RNN được cấu hình là **$h = 64$**.

### Bước 1: Rút trích Tri thức Y khoa (Semantic Extraction)
*Tuyệt chiêu dùng Text dạy Số*
*   **Dữ liệu thô:** Tác giả lên ChatGPT prompt 36 câu hỏi: *"Nhịp tim là gì? Nó liên quan gì đến tử vong ICU?"*. ChatGPT nhả ra 36 đoạn văn bản.
*   **Biến đổi:** Đút 36 đoạn văn này vào mô hình ngôn ngữ **BERT** (đã pretrain bằng tiếng Anh, đóng băng trọng số). Rút lấy vector `[CLS]` của mỗi đoạn văn.
*   **Format Output ($E$):** Ma trận Ngữ nghĩa kích thước **`[36, 768]`**.
    *   *Ý nghĩa:* BERT là thiên tài ngôn ngữ. Nó tự đọc hiểu và kéo vector của "Nhịp tim" nằm sát với vector "Huyết áp" trong không gian 768 chiều, và đẩy vector "Bạch cầu" ra xa. Mô hình Số học bây giờ đã **sở hữu trực giác y khoa của con người**.

### Bước 2: Chế tạo "Não riêng" cho từng biến (Variable-specific Parameters)
*Nếu dùng 1 mạng RNN chung cho cả 36 biến thì Nhịp tim sẽ bị xử lý giống hệt nồng độ Kali (rất vô lý).*
*   **Biến đổi:** 
    *   Lấy ma trận $E$ `[36, 768]`, cho qua lớp Linear giảm chiều xuống thành ma trận Query $Q$ kích thước `[36, 16]`.
    *   Mô hình khởi tạo một "Bể trọng số" (Weight Pool) $W$ chung, kích thước `[16, I, O]` (I, O là đầu vào/ra của RNN).
    *   Nhân ma trận: $\Theta = Q \times W$.
*   **Format Output ($\Theta$):** Một Tensor khổng lồ kích thước **`[36, I, O]`**.
    *   *Ý nghĩa:* Lúc này, mô hình đã nặn ra được **36 bộ trọng số RNN riêng biệt**. Bộ RNN số 1 chuyên phân tích sóng nhịp tim, bộ RNN số 15 chuyên phân tích sự biến thiên của Bạch cầu.

### Bước 3: Tạo Đồ thị Động (Dynamic Graph Generation)
*Tạo bản đồ xem biến nào đang chi phối biến nào tại mốc thời gian $t$.*

*   **Pha 3.1 (Đồ thị Tĩnh - Sách giáo khoa):** Tính Cosine Similarity chéo giữa 36 vector trong ma trận $E$. Ta được ma trận $A$ kích thước **`[36, 36]`**. (Đây là kiến thức vĩnh cửu: Nhịp tim và Huyết áp luôn có liên kết mạnh).
*   **Pha 3.2 (Đồ thị Động - Thực tế lâm sàng tại mốc $t=15$):**
    *   *Masking:* Tại mốc $t=15$, y tá KHÔNG ĐO chỉ số BUN. Mô hình dùng Ma trận Mask $M^{(15)}$ xóa vĩnh viễn mọi cạnh nối với BUN trong đồ thị $A$.
    *   *Density-aware:* Mô hình dò xem Nhịp tim đang được đo với tần suất (mật độ) dày hay thưa. Nếu y tá đo Nhịp tim liên tục 5 phút/lần $\rightarrow$ Chứng tỏ bệnh nhân đang nguy kịch tim mạch $\rightarrow$ Tính toán Hệ số Mật độ (Density Score) và **nhân bản to** trọng số cạnh nối của Nhịp tim lên.
*   **Format Output ($G^{(t)}$):** Tại mốc $t=15$, ta có một ma trận Đồ thị kích thước **`[36, 36]`** phản ánh chính xác 100% tình hình đo đạc thực tế của bệnh nhân lúc đó.

### Bước 4: Mạng GCRNN (Cỗ máy vượt thời gian)
*Kết hợp Graph Convolution và RNN để chạy dọc qua 50 mốc thời gian.*

Tại mốc thời gian $t=15$:
*   **Input:** Giá trị đo được hiện tại $X^{(15)}$ kích thước `[36, k]` và Trạng thái ẩn kế thừa từ quá khứ $H^{(14)}$ kích thước `[36, 64]`.
*   **Biến đổi 1 (Truyền tin qua Graph):** Đem Trạng thái ẩn $H^{(14)}$ nhân với Đồ thị $G^{(15)}$. Nhờ mạng lưới đồ thị này, nếu Huyết áp đang biến động xấu, nó sẽ "báo động" (truyền thông tin) sang trạng thái ẩn của Nhịp tim.
*   **Biến đổi 2 (Cập nhật RNN):** Dùng 36 bộ não $\Theta$ (tạo ở Bước 2) để tính toán Trạng thái ẩn mới.
*   **Biến đổi 3 (Cơ chế lờ đi dữ liệu khuyết - BÍ QUYẾT ĂN TIỀN):** 
    *   Biến nào CÓ ĐO ở phút 15 $\rightarrow$ Áp dụng trạng thái ẩn mới.
    *   Biến nào KHÔNG ĐO $\rightarrow$ Bê nguyên trạng thái ẩn từ quá khứ sang: $H_i^{(15)} = H_i^{(14)}$. **Tuyệt đối không nội suy (impute) dữ liệu giả.**
*   **Format Output:** Trạng thái ẩn $H^{(15)}$ kích thước **`[36, 64]`**. Cứ thế chạy lặp vòng (Loop) cho đến mốc $t=50$.

### Bước 5: Phân loại cuối cùng (Classification)
*   Sau khi RNN chạy xong mốc $t=50$, ta có ma trận trạng thái cuối cùng $H^{(50)}$ kích thước `[36, 64]`.
*   Gộp (Sum) theo chiều 64 để biến thành 1 vector `[36]` chiều (chứa tinh hoa của 36 biến).
*   Gắn thêm vector tĩnh (Tuổi, Giới tính).
*   Nhân với lớp Linear và cho qua Softmax $\rightarrow$ **Output: 1 con số tỷ lệ tử vong.**