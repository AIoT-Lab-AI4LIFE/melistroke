# Bạch Mai · Rà soát dữ liệu đột quỵ

Ứng dụng nội bộ cho bác sĩ nghiên cứu, theo [đặc tả đã thống nhất](../docs/dataset_schema/bachmai_stroke_review_web_spec.md). Mọi lệnh dưới đây chạy từ thư mục `bachmai_review`. Docker Compose dùng dự án `bachmai-review`, PostgreSQL 17, FastAPI và React/TypeScript. Nginx là điểm truy cập duy nhất. Web dùng các đề xuất đã có trong báo cáo, không gọi mô hình và không gửi dữ liệu đến HIS.

## Mở ứng dụng

- Mở [https://localhost:8463](https://localhost:8463) trên máy chủ. Nếu dùng VS Code Remote SSH, chuyển tiếp cổng 8463 ở mục **Ports** và giữ quyền riêng tư. Cũng có thể dùng đường hầm sau từ máy cá nhân.

```bash
ssh -N -L 8463:127.0.0.1:8463 azureuser@TEN_MAY_CHU
```

- TLS tự ký cho localhost. Kiểm tra dấu vân tay chứng chỉ trên máy chủ qua kết nối tin cậy trước khi dùng. Nếu mở rộng cho nhóm, cấu hình chứng chỉ nội bộ được tin cậy và đường truy cập riêng.
- Tài khoản ban đầu ở hai dòng `DOCTOR_USER`, `DOCTOR_PASSWORD` trong `.env` cục bộ. Xem bằng trình soạn thảo riêng trên máy chủ. Không chia sẻ toàn bộ tệp vì có cả mật khẩu PostgreSQL. Mỗi người cần một tài khoản riêng.

```bash
openssl x509 -in private/site.crt -noout -fingerprint -sha256 -dates
curl --cacert private/site.crt https://localhost:8463/api/v1/health
docker compose ps
```

## Một phiên rà soát

1. Mở **Việc của tôi** hoặc **Tất cả hồ sơ**. Chọn đơn vị bệnh nhân hoặc lượt điều trị. Tìm theo mã NC hoặc LT. Chọn RQ1–RQ5 để ưu tiên nhóm thông tin cần kiểm tra. Bộ lọc này giữ ca chưa rõ, không định nghĩa cohort nghiên cứu. Các thẻ trên cùng đếm lượt theo phạm vi truy cập, số dưới bộ lọc đếm kết quả đang xem.
2. Chọn **Nhận rà soát**. Phân công thông thường giữ toàn bộ bệnh nhân để một người có thể liên kết nhiều lượt. **Danh sách** giữ phân công để làm tiếp. **Trả hồ sơ** giải phóng phân công. Việc trả hồ sơ không làm trường chưa duyệt thành đã duyệt.
3. Chọn lượt trên dòng thời gian. Dòng thứ hai hiển thị các biến cố bác sĩ đã tạo và liên kết. Bác sĩ có thể ghi đợt ở nơi khác chỉ biết năm. Lượt đang mở là nơi ghi nhận thông tin. Dùng **Liên kết** để chỉ rõ quan hệ điều trị thực tế.
4. Chọn hàng trong nhóm, đọc **Bằng chứng**, **JSON gốc**, **So sánh** hoặc **Lịch sử**. Bản hiển thị JSON được tách theo đúng đối tượng, che các khóa nhạy cảm. Tệp nguyên bản lưu riêng, tài khoản DB của API không được đọc bảng tệp. Một trích đoạn có thể chỉ định vị được tới trường. Thông tin đã che ở cả hai bản không thể so sánh chi tiết trên web.
5. Chọn nhận định và căn cứ rồi lưu. Khi tra HIS, điền loại tài liệu, mốc lâm sàng và ngày tra. Chỉ ghi dữ liệu nghiên cứu đã khử định danh. Không gõ tên, số điện thoại, số bệnh án thực hoặc giấy tờ vào ghi chú. Nếu nghi nguồn còn định danh, chọn **Báo định danh** để chặn hiển thị và báo đầu mối dữ liệu nội bộ xử lý.
6. Chờ **Đã lưu nháp** hoặc **Đã lưu quyết định** trước khi rời màn hình. Nháp từng trường lưu trên máy chủ. Cửa sổ thêm bản ghi chỉ ghi khi bấm **Lưu bản ghi**. Khi gặp xung đột phiên bản, đọc lại giá trị hiện tại rồi mới nộp. Đóng từng nháp trước khi trả hồ sơ.
7. **Vẫn chưa rõ** kết thúc việc kiểm tra với giá trị thiếu. **Không áp dụng** loại trường khỏi mẫu số. **Chờ đối chiếu HIS** và **Cần hội ý** giữ trường trong hàng đợi. Không có thao tác ký toàn bộ. Lượt có thể có nhiều bản nguồn, nhiều lần đo và nhiều biến cố. Khi nhập sai có thể hủy bản ghi lặp thêm tay hoặc lượt thêm tay với lý do. Hệ thống giữ lịch sử, kiểm tra liên kết còn hiệu lực và bảo vệ lượt từ nguồn.
8. Thêm bệnh nhân bằng mã giả danh đã kiểm tra hoặc bỏ trống để tạo mã chờ đối soát. Bản ghi đã hủy vẫn giữ mã để tránh tái sử dụng. Đối soát thủ công do nhóm dữ liệu thực hiện. Không gộp tự động theo tuổi, giới hoặc ngày.

## Tài khoản và đọc độc lập

Tạo tài khoản hoặc đặt lại mật khẩu bằng lệnh sau. Lệnh hỏi mật khẩu qua terminal, yêu cầu ít nhất 14 ký tự. Chạy lại với cùng tên sẽ đặt lại mật khẩu, cập nhật tên hiển thị và hủy phiên cũ. `ops init` không thay mật khẩu tài khoản đã tồn tại. Đổi mật khẩu qua lệnh không tự cập nhật `.env`.

```bash
docker compose run --rm ops doctor bs01 "Bác sĩ 01"
docker compose run --rm ops doctor bs02 "Bác sĩ 02"
docker compose run --rm ops doctor bs03 "Bác sĩ 03"
docker compose run --rm ops independent LT-MA_LUOT bs01 bs02 bs03 stroke
```

Thay `LT-MA_LUOT` bằng mã lượt được phép. Chọn một phạm vi trong `stroke` (cấp, tiền sử và quan hệ đợt), `age` hoặc `af` (rung nhĩ và cuồng nhĩ). Cần ba tài khoản khác nhau và bệnh nhân không có phân công đang mở. Hai người đầu đọc nguồn JSON đã che định danh của bệnh nhân và chỉ nhận biểu mẫu trung tính. Khi cả hai nộp, hệ thống đối chiếu hành động và giá trị theo trường. Nếu có bất đồng, người thứ ba kết luận toàn phạm vi, có thể giữ chưa rõ. Để đánh giá trích xuất độc lập, nhóm điều phối nên chọn bác sĩ chưa xem ca đó ở chế độ có gợi ý. Thao tác **Cần hội ý** thông thường tạo cờ trong danh sách, khác với đợt đọc đôi được phân công qua CLI.

Tắt tài khoản bằng `docker compose run --rm ops disable bs01`. Đóng các phân công trước khi tắt. Phiên đăng nhập có thời hạn 8 giờ.

## Chuyển website sang máy chủ khác bằng bản sao database

Gói chuyển ngày 15/12/2026 gồm `restore.sh` và `private/bachmai_review.dump`. Máy đích cần Docker Engine, Docker Compose v2 (đã thử với 2.28.1) và kết nối để tải image, thư viện khi build. Không cần cài Python, Node, OpenSSL hay PostgreSQL trên máy đích. Không cần sao chép dữ liệu raw, hai báo cáo, `.env` hay chứng chỉ cũ.

1. Trên máy đích, lấy code từ Git và vào thư mục `bachmai_review`. Đặt `restore.sh` cạnh `compose.yaml` nếu commit đã lấy chưa có script.
2. Dùng SSH/SCP để chuyển riêng tệp `bachmai_review.dump` vào thư mục `private/` trên máy đích. Tệp chứa bệnh án, văn bản và bằng chứng nguồn, có nén nhưng không được mã hóa riêng. Giới hạn quyền truy cập và không đưa vào Git, image hoặc thư mục web.
3. Chạy lệnh sau với database đích trống. Nếu lưu tệp ở nơi khác, truyền đường dẫn làm đối số duy nhất.

```bash
sh restore.sh
```

Script kiểm tra SHA-256 của đúng bản chuyển, từ chối ghi đè database đã có schema, tạo cấu hình cục bộ, nạp PostgreSQL trong một giao dịch, kiểm tra số lượng và khởi động web. Tài khoản `bacsi` giữ phân công và lịch sử với mật khẩu mới ở `DOCTOR_PASSWORD` trong `.env` trên máy đích. Bản chuyển không mang theo mật khẩu cũ hay phiên đăng nhập. Sau khi khôi phục, mở `https://localhost:8463` qua đường hầm SSH như trên. Các lần khởi động sau chỉ cần `docker compose up -d --wait`.

Đây là ảnh chụp dữ liệu tại thời điểm xuất. Thay đổi ở máy cũ sau đó không tự đồng bộ sang máy mới. Script gắn với checksum của tệp này. Bản sao vận hành do `backup.sh` tạo có quy trình riêng.

## Triển khai từ JSON và báo cáo phân tích

```bash
./deploy.sh
docker compose run --rm ops stats
```

Lần đầu, `setup.sh` sinh bí mật và chứng chỉ cục bộ nếu chưa có. `deploy.sh` build ảnh, khởi động PostgreSQL, áp dụng migration, tạo tài khoản, nhập toàn bộ gói và chờ 3 dịch vụ khỏe. Từ lần sau, có thể dùng `docker compose up -d --wait` để mở lại dịch vụ đã cài. `docker compose stop` dừng mà giữ volume. Không dùng `down -v` cho dự án chính. Không xóa hay tự tạo lại `.env` khi đang dùng volume hiện hành.

Chỉ container quản trị ngắn hạn có mount đọc bốn thư mục JSON `-deid` cùng kết quả `bachmai_dataset_paper_rules` và `bachmai_dataset_paper_enriched`. Tất cả hồ sơ hiện tại nằm trong gói đã ghép. BN1–BN3 cung cấp bối cảnh từng hoặc đang có đột quỵ ở cấp bệnh nhân. BN4 là nguồn hỗn hợp. Web không dùng nguồn giao dữ liệu để tự kết luận đợt cấp hoặc tái phát.

Khi tiếp nhận thêm dữ liệu cùng định dạng, sao lưu trước. Chốt các lượt đọc độc lập và dùng hai báo cáo có cùng đầu vào. Ưu tiên kiểm tra khi bác sĩ không đang sửa.

```bash
./backup.sh
docker compose run --rm ops check
docker compose run --rm ops import
docker compose run --rm ops stats
```

Nếu checksum, mã ghép, danh mục tệp hoặc sự tương thích giữa hai báo cáo có lỗi, quy trình dừng trước khi thay dữ liệu lâm sàng. Nhập cùng một gói đã hoàn tất sẽ bỏ qua. Nếu có tệp JSON mới chưa qua báo cáo, lệnh tùy chọn `docker compose run --rm ops raw-only` chỉ thêm lượt hoàn toàn mới trong bốn thư mục đã cấu hình, không thay đề xuất của lượt hiện có. Nếu bản mới chồng lượt đã nhập, tạo lại cả hai báo cáo. Đợt ngoài BN1–BN4 cần bổ sung cấu hình nguồn và xác nhận ngữ nghĩa.

## Xuất nghiên cứu và kiểm thử

```bash
docker compose run --rm ops export dot_01
python checks/verify_snapshot.py private/dot_01
```

Mỗi thư mục xuất có tên duy nhất, quyền chỉ đọc sau khi hoàn tất và danh mục checksum. Lệnh kiểm tra trên máy chủ dùng Python 3.11 trở lên. Các tệp JSONL gzip gồm `patients`, `encounters`, `coverage`, `pipeline_inputs` và `records`. Mỗi bản ghi có `kind`, khóa bệnh nhân, khóa lượt và các trường. Tách `suggested`, `rule`, `origin`, `state`, `accepted` và căn cứ xác minh khi có. Chỉ dùng `accepted` cho giá trị đã được duyệt. Trường đang đọc độc lập chưa chốt, bị mở lại hoặc chưa xác định không có giá trị được chấp nhận. Mặc định loại nội dung tự do, danh tính người duyệt và JSON gốc. Mốc còn thiếu giữ nguyên độ chính xác. Xác minh hồi cứu không xác định thời điểm thông tin từng sẵn sàng cho dự báo.

`backup.sh` tạo bản sao PostgreSQL đầy đủ trong `private` kèm SHA-256, bỏ phiên đăng nhập. Bản sao chứa dữ liệu nhạy cảm, khác bản xuất nghiên cứu. Tệp sao lưu cục bộ chưa được mã hóa riêng. Giữ vùng lưu trữ an toàn, sao lưu ra kho nội bộ có kiểm soát và quản lý bí mật riêng theo quy trình dự án. Kiểm tra khôi phục trên dự án Compose tạm, không ghi đè cơ sở dữ liệu chính.

```bash
(cd web && npm ci && npx playwright install chromium)
docker compose build api web
./check.sh
```

Có thể đặt `BROWSER_PATH` trỏ đến Chromium có sẵn. `./check.sh private/ten-ban-sao.dump` dùng tệp đã có cùng `.sha256`. Script dựng PostgreSQL mới, khôi phục bản sao, áp dụng migration, chạy các kiểm thử API với quyền web, khởi động web thử ở localhost 18463, chạy Chromium rồi dọn dự án thử. Kiểm thử trình duyệt dùng tài khoản khởi tạo và cần dữ liệu BN2 có nhiều nguồn. Không chạy kịch bản ghi thử trên dự án chính.

## Phạm vi và giới hạn

- Bác sĩ cùng dự án có thể nhận hồ sơ trong danh sách chung. Mỗi phân công có kiểm tra quyền phía API. Chưa phân vùng theo bệnh viện hay dự án khác.
- Độ ưu tiên thể hiện nhu cầu rà soát dữ liệu. Giá trị từ JSON, rule và LLM vẫn là gợi ý. Cần thử nghiệm sử dụng với bác sĩ và kiểm tra định danh còn sót trước khi mở rộng cho cả nhóm.
- Không tự suy diễn chuỗi biến cố, nguyên nhân, mốc theo dõi hoặc kết quả sau chuyển viện. Các chỉ số dẫn xuất, cohort và nhãn nghiên cứu được tính ngoài hệ thống.
- Bí mật đăng nhập và dữ liệu nội bộ không được chia sẻ qua Git. Không công khai cổng ứng dụng hoặc mở trực tiếp cổng cơ sở dữ liệu.

