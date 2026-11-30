# Quy trình xây dựng project – từ đặc tả đến phát hành

Phiên bản 1.0 · Quy trình tổng quát, dùng lại cho nhiều loại project

## 0. Tài liệu này dùng để làm gì

Tài liệu mô tả một quy trình xây dựng phần mềm theo giai đoạn: từ ý tưởng, qua đặc tả, dữ liệu, lõi nghiệp vụ, lớp điều phối, tính năng phức tạp, đánh giá, đến phát hành và vận hành. Quy trình phù hợp nhất với project có dữ liệu thật, có quy tắc nghiệp vụ cần tính đúng, và có thể có thành phần AI. Các phần không cần có thể bỏ theo mục 13.

Mỗi giai đoạn được mô tả bằng:

- **Mục tiêu:** giai đoạn này giải quyết vấn đề gì.
- **Các bước:** việc cần làm, theo thứ tự.
- **Đầu ra và cổng:** sản phẩm phải có và điều kiện để sang giai đoạn sau.
- **Lưu ý:** lỗi thường gặp và cách tránh.

Cách dùng nhanh:

1. Đọc mục 1 (nguyên tắc) và mục 2 (bản đồ giai đoạn).
2. Chép bộ khung tài liệu ở mục 3 và các mẫu ở mục 12 vào repo mới.
3. Chọn biến thể ở mục 13 và xóa những giai đoạn không cần.
4. Mỗi task đi theo vòng lặp ở mục 5. Trước khi đánh dấu xong, đối chiếu với Definition of Done ở mục 12.4.

Các ví dụ trong tài liệu chỉ để minh họa và có thể thay bằng nội dung của project đang làm.

## 1. Mười nguyên tắc nền tảng

| # | Nguyên tắc | Ý nghĩa thực tế |
|---|---|---|
| 1 | Đặc tả trước, code sau | Có một bản đặc tả được chủ dự án duyệt trước khi viết dòng code đầu tiên. Code mâu thuẫn với đặc tả thì sửa một trong hai ngay, không để lệch. |
| 2 | Một nguồn sự thật cho mỗi thứ | Đặc tả cho yêu cầu, ADR cho quyết định, TASKS cho tiến độ, code cho cách làm. Tài liệu trỏ tới nhau, không chép lại nội dung của nhau. |
| 3 | Phần xác định trước, phần thông minh sau | Dữ liệu, quy tắc nghiệp vụ và các hàm tính toán chạy bằng code, có test, xong trước. AI, UI và tính năng "khôn" chỉ đặt lên trên một lõi đã đúng. |
| 4 | Lát mỏng, chạy được từ đầu đến cuối | Mỗi task tạo ra một lát dọc nhỏ (schema → use case → adapter → test) chạy được, thay vì làm xong cả một tầng rồi mới nối. |
| 5 | Test trước, có đáp án độc lập | Viết test trước khi đổi hành vi. Đáp án tham chiếu lấy từ nguồn độc lập (truy vấn viết tay, tính tay), không lấy từ chính hệ thống. |
| 6 | Quy tắc phải nằm trong code | Một quy tắc chỉ nằm trong prompt hay tài liệu chưa phải là kiểm soát. Ranh giới kiến trúc, quyền truy cập và an toàn đều được cưỡng chế bằng code, linter hoặc test. |
| 7 | Quyết định khó đảo ngược được ghi lại | Mỗi quyết định như vậy có ADR: bối cảnh, phương án, lựa chọn, hệ quả. Chủ dự án chốt các mốc quyết định; agent không tự chốt. |
| 8 | Đo trước, chốt sau | Ngân sách thời gian, lựa chọn model hay thư viện, ngưỡng hiệu năng được chốt sau khi đo trên dữ liệu thật, không đoán trước. |
| 9 | Bằng chứng trước khi tuyên bố xong | "Xong" nghĩa là đã chạy test, đã chạy thật và có số liệu. Kết quả ghi vào TASKS kèm con số. |
| 10 | Mặc định an toàn | Quyền tối thiểu; dữ liệu không tin cậy được coi là dữ liệu, không bao giờ là lệnh; secret không vào git, không vào log. |

## 2. Bản đồ giai đoạn

Thứ tự giai đoạn đi từ nền móng lên trên: môi trường, hiểu dữ liệu, lõi xác định, rồi mới đến lớp điều phối, tính năng phức tạp và hoàn thiện.

| Giai đoạn | Mục tiêu | Đầu ra chính | Cổng để qua giai đoạn sau |
|---|---|---|---|
| G-1. Khởi tạo và đặc tả | Hiểu bài toán, viết và duyệt đặc tả | Đặc tả v1.0 (bản chủ + bản Markdown cho agent), AGENTS.md, SKILLS_MANIFEST.md, TASKS.md | Chủ dự án duyệt đặc tả |
| G0. Chuẩn bị môi trường | Repo chạy được, có CI, có kỷ luật kiến trúc | Lockfile, linter, test runner, khung thư mục, DB trong container, tài khoản DB tách vai trò, cấu hình, logging, CI | CI xanh trên repo chưa có logic |
| G1. Khảo sát dữ liệu và miền | Hiểu dữ liệu thật trước khi thiết kế | Data dictionary, báo cáo chất lượng, schema đã chốt, định nghĩa chỉ số, truy vấn tham chiếu, ADR, skill miền | Schema và định nghĩa chỉ số được duyệt |
| G2. Lõi xác định | Mọi use case cho kết quả đúng, có test | Migration, contract dùng chung, hàm domain, use case, repository, API, integration test | Mọi use case khớp đáp án tham chiếu trên dữ liệu thật |
| G3. Khung điều phối | Một đường đi đầu đến cuối với chi phí thấp nhất | Contract giữa các thành phần, phân quyền, routing, luồng cơ bản, kiểm tra tự động, ngân sách, trace, endpoint | Mọi chức năng cơ bản chạy end to end |
| G4–G5. Tính năng phức tạp | Các luồng nhiều bước, nhiều nhánh | Luồng nghiệp vụ, nhánh xử lý, kiểm tra nội dung, kịch bản test | Mọi kịch bản chấp nhận đạt |
| G6. Đánh giá và hoàn thiện | Đo chất lượng, chốt lựa chọn kỹ thuật, giao diện, bảo mật, phát hành | Bộ câu hỏi/ca kiểm thử vàng, bộ chấm, so sánh phương án, UI, rà soát bảo mật, README, báo cáo đánh giá, dựng lại từ đầu | Dựng lại từ đầu thành công, đủ test |
| G7. Vận hành | Đưa vào dùng thật và cải tiến | Giám sát, phản hồi người dùng, vòng cải tiến | Theo SLO đã thỏa thuận |

Ghi chú về thứ tự:

- Khi có nhiều tính năng phức tạp, làm trước tính năng dùng lại nhiều phần nền nhất và có ít rủi ro tính toán nhất. Tính năng sau sẽ dùng lại hạ tầng đã được kiểm chứng.
- Các task trong cùng giai đoạn có thể song song khi không phụ thuộc nhau, ví dụ các use case độc lập sau khi đã có contract dùng chung.

## 3. Bộ khung tài liệu của repo

Đây là bộ tài liệu tối thiểu. Mỗi file có một vai trò, không trùng nhau.

```text
AGENTS.md                      # luật cho coding agent: đọc gì trước, quy tắc kỹ thuật
PROJECT_SPEC.md                # đặc tả dạng agent đọc được, đánh số mục khớp bản chủ
SKILLS_MANIFEST.md             # danh sách skill cần có, nguồn, khi nào cài
README.md                      # mục đích, chạy lần đầu, cấu hình, kiểm thử, giới hạn
docx/                          # đặc tả gốc đã duyệt (bản chủ, bản dịch nếu có)
docs/
  TASKS.md                     # danh sách task theo giai đoạn, kết quả và số đo
  decisions/                   # ADR-NNN-<chu-de>.md và README mục lục
  data/                        # data dictionary, chất lượng dữ liệu, schema, định nghĩa chỉ số
  business/                    # phân tích nghiệp vụ, use case
  evaluation_report.md         # báo cáo đánh giá cuối
.agents/
  skills/<ten-skill>/SKILL.md  # skill quy trình (cài) và skill riêng project (tự viết)
  references/                  # definition-of-done, checklist bảo mật/hiệu năng/quan sát
.github/workflows/ci.yml
.env.example                   # mọi biến cấu hình, không có giá trị secret
```

Quy tắc giữ tài liệu sống:

- Đặc tả Markdown phải khớp bản chủ đã duyệt. Khi hai bản lệch nhau, bản chủ thắng và bản Markdown được sửa lại.
- Mỗi quyết định đã chốt được cập nhật vào đặc tả (mục "quyết định đã chốt" kèm ngày) và vào ADR nếu khó đảo ngược.
- TASKS.md ghi kết quả thật của mỗi task: file đã tạo, số test, số đo, lỗi phát hiện khi chạy thật.
- README viết theo trạng thái hiện tại, không kể lịch sử thay đổi.

## 4. Chi tiết từng giai đoạn

### 4.1 G-1. Khởi tạo và đặc tả

**Mục tiêu:** biến ý tưởng thành một bản đặc tả có thể kiểm chứng.

Các bước:

1. Viết đề xuất ngắn: nhóm người dùng, nhu cầu, ví dụ yêu cầu thật của từng nhóm.
2. Viết đặc tả đánh số mục theo khung ở mục 12.2: tóm tắt, nguyên tắc cốt lõi, phạm vi trong/ngoài, những điều hệ thống không bao giờ làm, dữ liệu, định nghĩa chỉ số, kiến trúc, chức năng, ngoại lệ, tiêu chí chấp nhận, yêu cầu phi chức năng, công nghệ, đánh giá, lộ trình, quyết định còn mở, rủi ro.
3. Đánh dấu rõ chỗ chưa chắc: `[PROPOSED]` cho đề xuất chưa chốt, `[CHỜ PROFILING]` cho điểm cần dữ liệu trả lời.
4. Chủ dự án duyệt. Ghi ngày duyệt vào đầu đặc tả.
5. Chuyển đặc tả sang Markdown (`PROJECT_SPEC.md`) để agent đọc, giữ đúng số mục.
6. Viết `AGENTS.md`: tài liệu bắt buộc đọc theo giai đoạn, quy tắc kỹ thuật không thương lượng.
7. Viết `SKILLS_MANIFEST.md`: skill cần ngay, skill cài theo giai đoạn, skill riêng project sẽ tự viết, skill không cần.
8. Tách lộ trình thành `docs/TASKS.md` với mã `P<giai đoạn>.<số>` và đánh dấu các mốc cần chủ dự án quyết định.

**Đầu ra:** đặc tả đã duyệt, AGENTS.md, SKILLS_MANIFEST.md, TASKS.md.

**Cổng:** chủ dự án duyệt đặc tả.

**Lưu ý:**

- Tiêu chí chấp nhận phải đo được (ví dụ "tổng các phần khớp tổng chung trong sai số 0,1%"), không viết kiểu "kết quả hợp lý".
- Viết kịch bản kiểm thử nghiệp vụ (mã hóa dạng S1, S2, …) ngay trong đặc tả. Chúng là bộ test chấp nhận về sau.
- Danh sách "ngoài phạm vi" và "hệ thống không bao giờ" quan trọng ngang danh sách "trong phạm vi": chúng chặn việc mở rộng phạm vi giữa chừng và về sau trở thành các test an toàn.

### 4.2 G0. Chuẩn bị môi trường

**Mục tiêu:** repo có kỷ luật ngay từ commit đầu, trước khi có logic nghiệp vụ.

| Bước | Việc | Ghi chú |
|---|---|---|
| 0.1 | `git init`, `.gitignore` loại dữ liệu thô, `.env`, file tạm | Dữ liệu lớn không vào git |
| 0.2 | Cấu hình dự án + lockfile, ghim phiên bản ngôn ngữ | Mọi lệnh cài và chạy theo lockfile |
| 0.3 | Linter, formatter, test runner, pre-commit | Pre-commit chạy cùng phiên bản công cụ đã ghim |
| 0.4 | Khung thư mục theo kiến trúc + kiểm tra quy tắc import tự động | Ví dụ: domain không import framework web, ORM, SDK bên ngoài |
| 0.5 | Container cho DB và dịch vụ phụ | Cổng chỉ mở trên 127.0.0.1 |
| 0.6 | Tài khoản DB tách vai trò: owner (migration, ETL) và reader (chỉ đọc) nếu đường phục vụ chỉ cần đọc | Có script kiểm tra quyền |
| 0.7 | `.env.example` + cấu hình có kiểu, đọc từ biến môi trường | Không commit secret |
| 0.8 | Logging có cấu trúc (JSON) với `trace_id`, che trường nhạy cảm | Làm trước khi có tính năng |
| 0.9 | CI: lint, quy tắc import, unit test, kiểm tra quyền DB, migration lên/xuống/lên | Action ghim theo commit SHA, quyền tối thiểu |

**Cổng:** CI xanh trên repo chưa có logic nghiệp vụ.

**Lưu ý:**

- Kiểm tra ranh giới kiến trúc bằng công cụ ngay từ G0 rẻ hơn nhiều so với sửa vi phạm khi code đã lớn.
- Tách tài khoản quyền thấp từ ngày đầu, và có test cố tình thử thao tác bị cấm để xác nhận bị từ chối.
- CI tạo mật khẩu dùng một lần cho DB tạm, không dùng secret thật.

### 4.3 G1. Khảo sát dữ liệu và miền nghiệp vụ

**Mục tiêu:** trả lời mọi câu hỏi về dữ liệu bằng số đo thật trước khi thiết kế schema và công thức.

Các bước:

1. **Nạp nguyên vẹn** dữ liệu nguồn vào một tầng `raw`, ghi manifest: tên file, kích thước, checksum, thời điểm nạp. Không sửa dữ liệu ở tầng này.
2. **Profiling tự động:** null, khóa, trùng lặp, grain (một dòng là gì), phân phối theo thời gian. Xuất ra file Markdown/JSON để đọc lại được.
3. **Trả lời các điểm chờ** trong đặc tả bằng truy vấn: giá trị có thể có của các cột trạng thái, giai đoạn ít dữ liệu, mức trùng lặp, quan hệ một-nhiều bất ngờ.
4. **Viết data dictionary và báo cáo chất lượng dữ liệu**, đánh mã từng vấn đề (Q1, Q2, …) để code và test trỏ tới được.
5. **Chốt schema tầng sạch:** bảng có kiểu, gắn cờ thay vì xóa, tổng hợp bảng con về đúng grain trước khi join.
6. **Chốt định nghĩa chỉ số:** công thức, mẫu số, bộ lọc mặc định, cỡ mẫu tối thiểu, ngưỡng thay đổi đủ ý nghĩa, các giai đoạn dữ liệu biên.
7. **Viết truy vấn tham chiếu bằng tay** trên tầng `raw`, có test trên fixture tính tay. Đây là đáp án độc lập cho mọi test về sau.
8. **Ghi ADR** cho schema, định nghĩa chỉ số và các quy ước khó đảo ngược.
9. **Viết skill miền riêng của project:** quy tắc grain, chống fan-out, mẫu truy vấn đúng/sai, red flags theo mã vấn đề.

**Đầu ra:** data dictionary, báo cáo chất lượng, schema và định nghĩa chỉ số đã duyệt, truy vấn tham chiếu, ADR, skill miền.

**Cổng:** chủ dự án duyệt schema và định nghĩa chỉ số.

**Lưu ý:**

- Profiling thường phát hiện điều đặc tả không lường trước: cột tưởng là khóa nhưng không duy nhất, mốc thời gian chỉ có phần ngày, quan hệ một-nhiều ở nơi tưởng là một-một. Mỗi phát hiện được ghi vào báo cáo chất lượng.
- Fan-out khi join bảng con là lỗi số phổ biến nhất. Quy tắc: tổng hợp về grain của bảng cha trước khi join, và có test so tổng của hệ thống với tổng tính trên một bảng.
- Các ngưỡng thống kê và cỡ mẫu tối thiểu được chốt ở giai đoạn này, không để tới lúc làm tính năng.

### 4.4 G2. Lõi xác định

**Mục tiêu:** mọi phép tính nghiệp vụ là code thuần, có test, đúng số trên dữ liệu thật.

Thứ tự làm:

1. Migration cho tầng sạch và index. Bước dựng chạy trong một transaction, có các kiểm tra so với `raw` và rollback khi lệch; ghi `build_info` (checksum nguồn, thời điểm, phiên bản bước dựng).
2. **Contract dùng chung** (shared kernel): kiểu kết quả có mã định danh mỗi lần gọi (`call_id`), kiểu khoảng thời gian có kiểm tra phạm vi, enum cho các giá trị cố định, giới hạn số dòng trả về.
3. **Hàm nghiệp vụ trong domain** kèm unit test đối chiếu số thật.
4. **Một lát dọc đầu tiên** đầy đủ: port → repository → use case → adapter vào (API, tool). Lát này làm mẫu cho các lát sau.
5. Các use case còn lại theo cùng mẫu, có thể song song.
6. **Integration test với DB thật:** đối chiếu truy vấn tham chiếu, test chống fan-out, test tài khoản quyền thấp bị từ chối khi thao tác bị cấm.
7. Gắn endpoint vào composition root, tham số dùng chung giữa các adapter vào, tham số lạ bị từ chối.

Cấu trúc một module theo Clean Architecture:

| File | Vai trò | Được import |
|---|---|---|
| `domain` | Quy tắc nghiệp vụ, công thức | Chỉ thư viện chuẩn, shared kernel |
| `ports` | Interface use case cần | `domain` |
| `use_cases` | Luồng nghiệp vụ, đọc/ghi dữ liệu qua port | `ports`, `domain` |
| `params` | Model tham số, kiểm tra đầu vào | `use_cases` trở xuống |
| `api`, `tool` | Adapter vào (HTTP, công cụ cho agent, CLI) | `params` trở xuống |
| `infrastructure` | Adapter ra (repository DB, client dịch vụ ngoài) | Port, domain |

**Cổng:** mọi use case khớp đáp án tham chiếu trên dữ liệu thật; CI chạy integration test trên fixture.

**Lưu ý:**

- Integration test trên dữ liệu thật tự bỏ qua khi chưa nạp dữ liệu, nên CI vẫn chạy được chỉ với fixture.
- Lỗi DB trả lỗi chung chung cho client, log chỉ ghi loại lỗi; mỗi response có `X-Trace-Id` do server sinh.
- Chọn công nghệ đơn giản nhất qua được số đo (ví dụ truy cập DB đồng bộ thay vì bất đồng bộ khi tải không cần), và ghi lý do vào ADR.

### 4.5 G3. Khung điều phối (lớp ứng dụng hoặc multi-agent)

**Mục tiêu:** một đường đi đầu đến cuối chạy được cho mọi chức năng cơ bản, rẻ và nhanh nhất có thể.

Các bước:

1. **Bản thử nhỏ để chốt công nghệ điều phối** (framework hay tự viết; sync hay async; có trạng thái hay không). Ghi ADR.
2. **Contract giữa các thành phần** (model có kiểu): kết quả của mỗi thành phần, ngữ cảnh chung, lời gọi công cụ, số liệu, bằng chứng, cảnh báo, state của một request.
3. **Ma trận phân quyền** thành phần × công cụ, cưỡng chế trong code, ghi log mọi lời gọi bị chặn.
4. **Port cho dịch vụ ngoài** (ví dụ LLM) có đầu ra có cấu trúc, và adapter cho nhà cung cấp cụ thể; cấu hình theo vai trò.
5. **Routing:** phân loại yêu cầu vào một danh sách ý định cố định, kiểm tra bằng schema; code kiểm lại tham số bắt buộc, hỏi lại hoặc từ chối.
6. **Thành phần chuyên trách** cho từng miền; code điền ngữ cảnh, code chép số từ kết quả công cụ.
7. **Luồng cơ bản end to end** cho mọi chức năng đơn giản.
8. **Kiểm tra tự động tầng 1 bằng code:** mọi số trong kết quả có nguồn, ngữ cảnh khớp, mẫu số có mặt.
9. **Ngân sách và timeout:** số lời gọi, độ sâu, số vòng kiểm tra, giây; trả kết quả từng phần khi chạm giới hạn.
10. **`trace_id` xuyên suốt,** log từng bước, không log nội dung nhạy cảm.
11. **Endpoint chính** và bộ nhớ phiên có TTL nếu cần hội thoại.
12. **Viết skill điều phối riêng của project** ghi lại vai trò, quy tắc, cách thêm thành phần mới.

**Cổng:** mọi chức năng cơ bản chạy end to end với dịch vụ thật, có số đo thời gian và chi phí.

**Lưu ý:**

- Gọi dịch vụ thật ngay khi có adapter. Nhiều lỗi (tham số không được hỗ trợ, giới hạn token, định dạng phản hồi) chỉ lộ ra khi gọi thật.
- Phương án "mạnh hơn" chưa chắc phù hợp hơn: đo thời gian, chi phí và chất lượng trên cùng đầu vào trước khi chọn.
- Thành phần sinh văn bản không nhận dữ liệu thô; nó chỉ nhận số đã định dạng, nên văn bản chép đúng chuỗi trong bảng.

### 4.6 G4–G5. Các luồng nghiệp vụ phức tạp

**Mục tiêu:** hiện thực các tác vụ nhiều bước, nhiều nhánh, đúng từng kịch bản trong đặc tả.

Các bước cho mỗi luồng:

1. Chốt các quyết định nghiệp vụ còn mở của luồng (ngôn ngữ đầu ra, có lưu trữ hay không, ai duyệt). Ghi ADR.
2. Dựng luồng: các bước song song, nhánh có điều kiện, bước tổng hợp.
3. Code tính các "sự thật" của tình huống để chọn nhánh. Thành phần AI không chọn nhánh nghiệp vụ.
4. Tách vai trò sinh nội dung khỏi vai trò kiểm tra.
5. Kiểm tra tầng 2 cho quy tắc ngôn ngữ (lời gọi riêng, không chung với bước sinh); tối đa N vòng trả lại.
6. Xử lý mọi ngoại lệ trong đặc tả: dữ liệu chứa câu giống chỉ dẫn, trùng lặp, thiếu dữ liệu, mâu thuẫn.
7. Test kịch bản bằng output giả lập và end to end; chọn dữ liệu thật cho từng kịch bản bằng truy vấn chỉ đọc có thứ tự cố định để chạy lại được.
8. Demo trên dữ liệu thật; đo thời gian từng bước.
9. Chốt ngân sách dựa trên số đo.

**Đầu ra:** luồng chạy end to end, test kịch bản, ADR, số đo thời gian.

**Cổng:** mọi kịch bản chấp nhận trong đặc tả đạt.

**Lưu ý:**

- Khi tính tất định quan trọng hơn sự linh hoạt, để code điều phối các bước và để thành phần AI chỉ làm phần ngôn ngữ. Cùng đầu vào và dữ liệu khi đó luôn cho cùng kết quả.
- Một kịch bản không tìm được dữ liệu thật vẫn được kiểm bằng dữ liệu giả, và điều đó được ghi rõ trong TASKS.
- Khi thành phần AI cần trích bằng chứng, cho nó tham chiếu qua mã ngắn do code đánh số (`D1`, `R2`), rồi code dịch ngược ra nguồn. Cách này an toàn hơn để nó tự chép mã định danh dài.

### 4.7 G6. Đánh giá và hoàn thiện

**Mục tiêu:** đo chất lượng bằng số, chốt các lựa chọn kỹ thuật, hoàn thiện giao diện, bảo mật và phát hành.

| Bước | Việc | Tiêu chí |
|---|---|---|
| 6.1 | Bộ ca kiểm thử vàng 30–50 ca, phủ mọi chức năng, ca thiếu dữ liệu, ngoài phạm vi, đầu vào độc hại | Đáp án từ truy vấn viết tay, tính lại mỗi lần chấm |
| 6.2 | Bộ chấm hai tầng: định tuyến (đúng luồng, công cụ, tham số, dừng đúng chỗ) và kết quả (số khớp, bám nguồn, cụm từ có/không có); chấm riêng từng thành phần | Mỗi ca sai được phân loại: lỗi hệ thống, lỗi bộ chấm hay lỗi kỳ vọng |
| 6.3 | Viết skill đánh giá và an toàn | Mỗi kiểm soát an toàn trỏ tới code và test |
| 6.4 | So sánh phương án (model, thư viện, cấu hình) trên cùng bộ, cùng dữ liệu | Chốt theo chất lượng, thời gian, chi phí |
| 6.5 | Giao diện theo cách người dùng làm việc, không theo cách dev thử | Tham khảo sản phẩm cùng loại; người dùng duyệt |
| 6.6 | Rà soát bảo mật theo STRIDE trên từng ranh giới tin cậy; chốt ngưỡng hiệu năng | Mục 10 |
| 6.7 | README, báo cáo đánh giá, ghim phiên bản thư viện, model và dữ liệu | Log khởi động ghi phiên bản đang chạy |
| 6.8 | Dựng lại từ đầu trong môi trường sạch, chạy đủ test | Không test nào bị bỏ qua |

**Cổng phát hành:** dựng lại từ đầu thành công trong một môi trường sạch, đủ test, có báo cáo đánh giá.

**Lưu ý:**

- Kỳ vọng của ca vàng được sửa theo quy tắc trong đặc tả, không theo kết quả lần chạy gần nhất.
- Đo dao động bằng cách chạy lại cùng ca nhiều lần khi có thành phần không tất định.
- Bước dựng lại từ đầu thường tìm ra lỗi mà môi trường dev che đi.
- Phiên bản giao diện đầu tiên hay là giao diện để dev thử. Hỏi người dùng thật sớm.

### 4.8 G7. Vận hành và cải tiến

Với project đưa vào dùng thật, thêm:

1. **SLO và cảnh báo:** độ trễ, tỷ lệ lỗi, chi phí mỗi ngày; cảnh báo khi vượt ngưỡng.
2. **Dashboard quan sát** từ log có cấu trúc: theo chức năng, thành phần, bước chậm nhất.
3. **Thu phản hồi người dùng** gắn với `trace_id`; mỗi kết quả sai trở thành một ca vàng mới.
4. **Chạy bộ vàng định kỳ** và mỗi khi đổi model, prompt, thư viện hoặc dữ liệu; so với lần trước.
5. **Kế hoạch rollback:** image có tag, migration xuống được, cờ tính năng cho phần rủi ro.
6. **Quy trình cập nhật dữ liệu:** dựng lại tầng sạch, kiểm tra, ghi `build_info` mới.
7. **Xác thực và phân quyền người dùng** khi hệ thống ra khỏi môi trường local.

## 5. Vòng lặp của một task

Mỗi task, dù nhỏ, đi qua cùng một vòng:

| # | Bước | Việc cụ thể | Skill hỗ trợ |
|---|---|---|---|
| 1 | Đọc | Đọc mục đặc tả liên quan, ADR liên quan, task trong TASKS.md, skill riêng của project | `using-superpowers` |
| 2 | Làm rõ | Nếu task đổi thiết kế: liệt kê phương án, chọn một, hỏi chủ dự án khi là quyết định của họ | `brainstorming` |
| 3 | Lập kế hoạch | Chia thành bước kiểm chứng được; xác định file chạm tới | `writing-plans` |
| 4 | Cô lập | Nhánh riêng hoặc worktree cho thay đổi lớn | `using-git-worktrees` |
| 5 | Test trước | Viết test thất bại cho hành vi mới; đáp án từ nguồn độc lập | `test-driven-development` |
| 6 | Hiện thực lát mỏng | Code tối thiểu để test qua; giữ ranh giới kiến trúc | `incremental-implementation`, `clean-architecture` |
| 7 | Kiểm tra | Lint, quy tắc import, unit, integration; chạy thật với dữ liệu hoặc dịch vụ thật | `verification-before-completion` |
| 8 | Gỡ lỗi khi sai | Tìm nguyên nhân gốc từ bằng chứng, không đoán và sửa thử | `systematic-debugging` |
| 9 | Rà soát | Đọc lại diff: đúng, an toàn, dễ hiểu, không thừa | `code-review-and-quality` |
| 10 | Ghi lại | Cập nhật TASKS.md (kết quả, số đo), đặc tả, ADR nếu có quyết định mới, skill nếu quy tắc thay đổi | `documentation-and-adrs` |
| 11 | Commit và PR | Commit theo Conventional Commits, có mã task; PR qua CI | `git-workflow-and-versioning` |

Mẫu ghi kết quả một task vào TASKS.md:

```text
- [x] **P2.4** <tên use case>: port, repository, use case, adapter, API.
  <file chính đã tạo>; <quy tắc nghiệp vụ đã cài>; <test: số lượng, đối chiếu với gì>;
  <chạy thật: ngày, kết quả, số đo>; <phần để lại cho task sau>.
```

## 6. Quy trình ra quyết định

1. **Nhận diện:** quyết định nào khó đảo ngược hoặc ảnh hưởng nhiều module (công nghệ, schema, công thức, ngôn ngữ, lưu trữ, ngân sách).
2. **Gắn mốc:** đánh dấu task đó là mốc cần chủ dự án quyết định trong TASKS.md.
3. **Chuẩn bị:** bản thử nhỏ hoặc số đo thật, các phương án và hệ quả của từng phương án.
4. **Hỏi chủ dự án:** đưa đề xuất kèm lý do, không tự chốt.
5. **Ghi ADR:** bối cảnh, quyết định, phương án đã cân nhắc, hệ quả, ngày, người chốt.
6. **Lan truyền:** cập nhật đặc tả (mục quyết định đã chốt), cấu hình mặc định, skill liên quan.
7. **Thay đổi về sau:** không sửa ADR cũ; viết ADR mới và đánh dấu ADR cũ `Superseded by ADR-XXX`.

Các loại quyết định nên chốt bằng số đo thay vì ước đoán: lựa chọn model hoặc thư viện (so trên bộ vàng), ngân sách thời gian cho từng luồng (đo luồng thật), ngưỡng hiệu năng (trung vị và giá trị lớn nhất trên bộ vàng), giới hạn đồng thời (theo tài nguyên mỗi request).

## 7. Kiến trúc tham chiếu

### 7.1 Modular Monolith với Clean Architecture

- Một ứng dụng, triển khai một lần, chia thành module nghiệp vụ độc lập.
- Mỗi module có cùng cấu trúc tầng (mục 4.4). Phụ thuộc chỉ hướng vào trong: adapter → use case → port → domain.
- Shared kernel chỉ chứa contract và quy tắc dùng chung, chỉ dùng thư viện chuẩn và thư viện validate.
- Composition root là nơi duy nhất lắp ráp adapter thật vào use case.
- Tách thành service riêng chỉ khi có lý do đo được (tải, nhóm phát triển, chu kỳ phát hành khác nhau).

### 7.2 Cưỡng chế ranh giới bằng công cụ

| Contract | Nội dung |
|---|---|
| Domain thuần | Domain và port không import framework web, ORM, driver DB, SDK bên ngoài, cấu hình |
| Kernel thuần | Shared kernel không import module, lớp điều phối, hạ tầng, logging |
| Lõi không có hạ tầng | Domain, port, use case không import hạ tầng hay lớp điều phối |
| Tầng trong module | `api`/`tool` → `params` → `use_cases` → `ports` → `domain` |
| Lớp điều phối | Không import SDK bên ngoài, hạ tầng, cấu hình (chỉ qua port) |

Các contract này chạy trong pre-commit và CI (ví dụ import-linter cho Python, dependency-cruiser cho JavaScript/TypeScript, ArchUnit cho Java), nên vi phạm bị chặn trước khi merge.

## 8. Mẫu cho hệ thống dùng LLM

Áp dụng khi project có LLM hoặc agent.

1. **Chỉ structured output.** Mỗi lời gọi model trả về một model có schema; không định tuyến bằng từ khóa.
2. **Schema kế hoạch là allowlist.** Schema chỉ liệt kê công cụ mà thành phần đó được gọi; registry kiểm lại lần nữa.
3. **Ngữ cảnh do code điền.** Khoảng thời gian, bộ lọc, mã đối tượng được chốt một lần, thành phần con không đổi được.
4. **Code tính và chép số.** Model không tính số; số đi từ kết quả công cụ sang câu trả lời qua code, kèm `call_id`.
5. **Diễn giải không thêm số.** Kiểm tra tầng 1 so mọi số, ngày trong văn bản với nguồn.
6. **Dữ liệu không tin cậy là dữ liệu.** Nội dung do người ngoài tạo (bình luận, email, tài liệu, thông báo lỗi) chỉ một thành phần cô lập đọc, đặt trong khối đánh dấu, không bao giờ là lệnh.
7. **Lỗi thành cảnh báo.** Công cụ lỗi hay rỗng thì dừng nhánh đó, ghi giới hạn; không đoán, không chuyển nội dung lỗi cho model.
8. **Ngân sách cứng.** Số lời gọi, độ sâu, vòng kiểm tra, giây; chạm giới hạn thì trả phần đã có và nói dừng ở đâu.
9. **Một `trace_id` cho mỗi request,** log từng bước, không log câu hỏi, câu trả lời hay nội dung nhạy cảm.
10. **Bộ nhớ hội thoại tối thiểu,** có TTL, không mang số liệu sang lượt sau (lượt sau gọi lại công cụ).
11. **Tách sinh và kiểm.** Bước kiểm tra dùng lời gọi riêng; nó chỉ báo vấn đề, không sửa nội dung.
12. **Model theo vai trò,** chọn bằng bộ vàng, ghim id model, ghi model thực sự phục vụ vào log.

Thêm cho mọi project dùng LLM:

- Không cho model viết hay chạy truy vấn hoặc lệnh tự do; nó chọn công cụ và điền tham số đã kiểm tra.
- Chỉ thêm RAG khi có tài liệu phi cấu trúc thật cần tra; câu hỏi trên dữ liệu có cấu trúc đi qua công cụ xác định.
- Hành động có tác dụng ra bên ngoài (gửi tin, thanh toán, sửa dữ liệu) chỉ làm khi đặc tả yêu cầu, và luôn có bước người duyệt.
- Dùng đa agent chỉ khi tác vụ cần nhiều miền, kế hoạch động, nhánh song song hoặc cô lập quyền. Tác vụ đơn giản đi đường tắt một thành phần.

## 9. Đánh giá chất lượng

| Thành phần | Cách làm |
|---|---|
| Đáp án tham chiếu | Viết tay, độc lập với code hệ thống, tính lại mỗi lần chấm, không lưu kết quả của hệ thống làm đáp án |
| Bộ ca vàng | 30–50 ca; phủ mọi chức năng, ca thiếu dữ liệu, ngoài phạm vi, đầu vào độc hại |
| Hai tầng chấm | Định tuyến (đúng luồng, công cụ, tham số, dừng) và kết quả (số trong dung sai, bám nguồn, cụm từ có/không có) |
| Chấm từng thành phần | Đầu vào cố định (output giả lập), ngoài chấm end to end |
| Kịch bản nghiệp vụ | Mỗi kịch bản có test với dữ liệu giả và, nếu có, một ca dữ liệu thật |
| Theo dõi | Số lời gọi, thời gian, token hoặc tài nguyên theo thành phần; chi phí chỉ tính khi có bảng giá |
| Báo cáo | Chỉ điểm số và lý do sai; không chứa dữ liệu nhạy cảm; ghi phiên bản model và dữ liệu |
| So sánh phương án | Cùng ca, dữ liệu, công cụ và tiêu chí; không so theo cảm nhận |

## 10. Bảo mật

Rà soát theo STRIDE trên từng ranh giới tin cậy: đầu vào người dùng, dữ liệu do bên ngoài tạo, output của model, lỗi từ dịch vụ khác, biến môi trường.

Checklist tối thiểu:

- Tài khoản DB quyền tối thiểu cho đường phục vụ, có `statement_timeout`.
- Mọi tham số qua schema; tham số lạ bị từ chối.
- Lỗi bất ngờ trả 500 chung chung kèm `trace_id`, log chỉ ghi loại lỗi.
- Header bảo mật và CSP chặt trên mọi response API.
- Endpoint ghi chỉ nhận JSON (chặn POST cross-site dạng form); không bật CORS khi không cần.
- Giới hạn đồng thời cho endpoint tốn tài nguyên (429 kèm `Retry-After`).
- Session id do server sinh.
- Secret chỉ trong biến môi trường; kiểm lịch sử git và log không có secret.
- Container chạy user không phải root, file hệ thống chỉ đọc, `cap_drop: ALL`, `no-new-privileges`, cổng chỉ mở trên 127.0.0.1 khi chạy local.
- Quét lỗ hổng thư viện trên lockfile.
- UI không hiển thị link hay ảnh từ dữ liệu không tin cậy.
- Ghi rõ rủi ro chấp nhận (ví dụ chưa có đăng nhập vì chỉ chạy local).

## 11. Git, CI và phát hành

- Nhánh `main` luôn xanh. Mỗi thay đổi đi qua nhánh riêng và PR.
- Tên nhánh theo loại: `feat/`, `fix/`, `docs/`, `release/`.
- Commit theo Conventional Commits, ghi mã task: `feat: add <use case> tool and API (P2.4)`.
- Mỗi commit là một thay đổi có nghĩa và qua được test.
- CI gồm: pre-commit (lint, format, quy tắc import, lockfile), unit test, build image, DB tạm với mật khẩu dùng một lần, kiểm tra quyền DB, migration lên/xuống/lên, integration test, log DB khi lỗi, dọn DB tạm.
- Container: image nhiều target (API, UI, worker), chỉ cài theo lockfile, có healthcheck; service `setup` chạy một lần để migration và nạp dữ liệu.
- Trước phát hành: dựng lại từ đầu trong một môi trường riêng (volume mới, cổng khác) để không đụng môi trường đang dùng.

Trình tự commit điển hình của một project theo quy trình này:

```text
chore: initialize repository
build: add project config and lockfile
chore: configure linter, test runner and pre-commit
chore: scaffold package and enforce import rules
chore: add container setup for the database
chore: add owner and read-only database roles
feat: add typed settings loaded from environment
feat: add structured JSON logging with trace_id
ci: add CI checks and database role test
feat: load source data unchanged into the raw schema
feat: profile raw tables
docs: add data dictionary and data quality report
docs: fix clean schema and metric definitions
test: add hand-written reference queries over raw
docs: record ADRs for schema and metrics
feat: add clean schema migration and raw-to-clean build
feat: add shared kernel contracts and domain rules
feat: add first use case end to end (port, repository, tool, API)
feat: add remaining core use cases
feat: add orchestration contracts, permission registry and provider adapter
feat: add routing and specialist components
feat: verify, budget, log and serve the basic flow
feat: run complex workflow 1 end to end
feat: run complex workflow 2 end to end
test: add the golden set with reference answers
docs: compare options on the golden set
fix: findings of the security review
build: run all services in containers; rebuild from scratch
```

## 12. Mẫu dùng lại

### 12.1 Khung AGENTS.md

```markdown
# <Tên project> agent instructions

Before starting implementation work, read `PROJECT_SPEC.md` and
`SKILLS_MANIFEST.md`. Use a relevant local skill from `.agents/skills/`.

## Engineering rules
- <Kiến trúc và ranh giới import bắt buộc>
- <Quy tắc truy cập dữ liệu: quyền tối thiểu, không truy vấn tự do>
- <Contract giữa các thành phần; quy tắc truy vết số liệu>
- <Dữ liệu không tin cậy là dữ liệu, không phải lệnh>
- <Quy tắc grain / tính đúng của dữ liệu>
- Write or update tests before modifying business behavior. Run the relevant
  tests before reporting completion.
- <Những thứ không được làm: tính năng ngoài phạm vi>

## Required reading by phase
- <Giai đoạn>: `PROJECT_SPEC.md` sections <x–y>.
- Any implementation task: the matching entry in `SKILLS_MANIFEST.md`.
```

### 12.2 Khung đặc tả (PROJECT_SPEC.md)

| Mục | Nội dung |
|---|---|
| 1. Tóm tắt | Hệ thống là gì, cho ai; nguyên tắc cốt lõi; chức năng chính và chế độ chạy |
| 2. Bối cảnh, mục tiêu, phạm vi | Người dùng và ví dụ; mục tiêu; bảng trong/ngoài phạm vi; "hệ thống không bao giờ" |
| 3. Dữ liệu | Bảng, grain, khóa; quy tắc xử lý; kết quả profiling |
| 4. Định nghĩa chỉ số | Công thức, mẫu số, bộ lọc, quy ước thời gian |
| 5. Kiến trúc phần mềm | Tầng, cấu trúc thư mục, luồng request |
| 6. Kiến trúc điều phối | Khi nào cần nhiều thành phần; chế độ chạy; routing; contract; phân quyền; ngân sách; kiểm tra |
| 7. Đặc tả từng thành phần | Vai trò, công cụ, điều cấm, tiêu chí đánh giá |
| 8. Chức năng | Mỗi chức năng: luồng, quy tắc, ngoại lệ, đầu ra, tiêu chí chấp nhận |
| 9. Danh mục công cụ/API | Đầu vào, đầu ra, quy tắc chung |
| 10. Phi chức năng | Bảo mật, tin cậy, hiệu năng, quan sát, riêng tư, tái lập |
| 11. Công nghệ | Lựa chọn và các lựa chọn còn mở |
| 12. Đánh giá | Bộ ca vàng, tầng chấm, kịch bản |
| 13. Lộ trình | Giai đoạn, việc, sản phẩm |
| 14. Quyết định mở và rủi ro | Bảng quyết định (đề xuất, hạn, trạng thái); rủi ro và cách giảm |

Với project không có dữ liệu riêng hoặc không có điều phối, bỏ mục 3–4 hoặc 6–7 tương ứng.

### 12.3 Khung ADR

```markdown
# ADR-NNN: <Tiêu đề quyết định>

## Status
Accepted | Proposed | Superseded by ADR-XXX

## Date
YYYY-MM-DD

## Context
- <Ràng buộc từ đặc tả, số đo, vấn đề cần giải quyết>

## Decision
- <Lựa chọn, nói cụ thể đến tên file, hằng số, mặc định>

## Alternatives considered
- <Phương án>: <lý do không chọn>

## Consequences
- <Được gì, mất gì, việc phải làm tiếp>
```

### 12.4 Definition of Done

Một task chỉ xong khi đạt cả tiêu chí chấp nhận riêng của nó và danh sách cố định dưới đây.

- **Đúng:** đạt tiêu chí chấp nhận; đã chạy thật, không chỉ biên dịch; test mới thất bại khi không có thay đổi và qua khi có; test cũ vẫn qua; ca biên và lỗi được xử lý.
- **Chất lượng:** tên và cấu trúc nói rõ ý định; không lặp logic nghiệp vụ; không code chết hay debug; thay đổi đúng phạm vi task; lint và format qua.
- **Tích hợp:** chạy cùng phần còn lại của hệ thống; migration, cấu hình đã tính; giao diện công khai tương thích ngược.
- **Tài liệu:** interface và hành vi người dùng thấy được ghi lại; quyết định đáng giữ có ADR; tài liệu viết theo trạng thái hiện tại.
- **Sẵn sàng phát hành:** đã xét bảo mật cho đầu vào không tin cậy; có log, trace cho đường mới; có đường rollback cho phần rủi ro; người duyệt trước khi merge.

### 12.5 Khung SKILLS_MANIFEST.md

| Nhóm | Skill | Khi nào |
|---|---|---|
| Quy trình | using-superpowers, brainstorming, writing-plans, using-git-worktrees, test-driven-development, systematic-debugging, verification-before-completion | Từ ngày đầu |
| Kỹ thuật chung | git-workflow-and-versioning, incremental-implementation, clean-architecture, api-and-interface-design, code-review-and-quality | Từ ngày đầu |
| Theo stack | Framework web, ORM/DB, test framework, container | Khi chốt stack |
| An toàn và vận hành | security-and-hardening, secrets-management, observability-and-instrumentation | Từ G0 |
| Theo giai đoạn | ci-cd-and-automation (G0), documentation-and-adrs (G1), frontend (khi làm UI), performance (khi có số đo chậm), shipping-and-launch (phát hành) | Khi đến giai đoạn |
| Riêng project | Skill miền dữ liệu (cuối G1), skill điều phối (cuối G3), skill đánh giá và an toàn (G6) | Sau khi quy tắc đã được duyệt |

Quy tắc: cài cả thư mục skill, không cài trùng tên, ghi nguồn và phiên bản; skill riêng project được viết sau khi quy tắc đã được duyệt, không thay bằng skill tải về; không cài skill cho phần nằm ngoài phạm vi.

## 13. Biến thể theo loại project

| Loại project | Giữ | Bớt | Thêm |
|---|---|---|---|
| Ứng dụng có LLM/agent trên dữ liệu có cấu trúc | Toàn bộ G-1 → G6 | — | G7 nếu đưa vào dùng thật |
| Web app/CRUD không có AI | G-1, G0, G2, G6 (bỏ so sánh model) | G3 thu gọn thành lớp ứng dụng; bỏ mục 8 | Xác thực, phân quyền người dùng, migration dữ liệu, test E2E trình duyệt, kiểm thử tải |
| Pipeline dữ liệu / analytics | G-1, G0, G1 (mở rộng), G2, G6 | G3–G5 | Lập lịch, kiểm tra chất lượng dữ liệu mỗi lần chạy, lineage, backfill, cảnh báo khi dữ liệu lệch |
| Thư viện / CLI | G-1 (rút gọn), G0, G2, G6 | DB, UI, G3–G5 | Semver, changelog, tài liệu API, phát hành lên registry, test trên nhiều phiên bản runtime |
| Ứng dụng mobile/frontend lớn | G-1, G0, G2, G6 | G1 thu gọn | Design system, test giao diện, accessibility, đo hiệu năng phía client, phát hành theo kênh |
| Prototype/khảo sát ý tưởng | G-1 rút gọn, G0 tối thiểu | ADR đầy đủ, bộ vàng lớn | Mốc quyết định "tiếp tục hay dừng" sau bản thử |

Khi bớt một giai đoạn, giữ lại cổng chất lượng của nó ở dạng nhỏ hơn. Ví dụ project không có dữ liệu riêng vẫn cần đáp án tham chiếu độc lập cho test.

## 14. Checklist tổng theo giai đoạn

**G-1. Khởi tạo**

- [ ] Đặc tả có phạm vi trong/ngoài, "không bao giờ", tiêu chí chấp nhận đo được, kịch bản kiểm thử.
- [ ] Chủ dự án đã duyệt; có ngày duyệt.
- [ ] Có AGENTS.md, SKILLS_MANIFEST.md, TASKS.md với các mốc quyết định.

**G0. Môi trường**

- [ ] Lockfile, linter, formatter, test runner, pre-commit.
- [ ] Quy tắc import tự động.
- [ ] DB trong container, tài khoản quyền tối thiểu, script kiểm tra quyền.
- [ ] Cấu hình có kiểu, `.env.example`, logging JSON có `trace_id`.
- [ ] CI xanh.

**G1. Dữ liệu và miền**

- [ ] Dữ liệu nguồn nạp nguyên vẹn có manifest.
- [ ] Profiling, data dictionary, báo cáo chất lượng có mã vấn đề.
- [ ] Schema sạch, định nghĩa chỉ số, ngưỡng đã duyệt; ADR.
- [ ] Truy vấn tham chiếu viết tay có test.
- [ ] Skill miền của project.

**G2. Lõi xác định**

- [ ] Migration và bước dựng có kiểm tra, rollback, `build_info`.
- [ ] Contract dùng chung, hàm domain có test.
- [ ] Mọi use case khớp tham chiếu trên dữ liệu thật; test chống fan-out; test tài khoản quyền thấp.
- [ ] API gắn vào composition root, tham số lạ bị từ chối.

**G3. Điều phối**

- [ ] ADR công nghệ điều phối và trạng thái.
- [ ] Contract, ma trận quyền, port cho dịch vụ ngoài.
- [ ] Routing, thành phần chuyên trách, luồng cơ bản end to end.
- [ ] Kiểm tra tầng 1, ngân sách, timeout, `trace_id`, endpoint.
- [ ] Skill điều phối của project.

**G4–G5. Luồng phức tạp**

- [ ] Quyết định nghiệp vụ đã chốt; ADR.
- [ ] Mọi nhánh và ngoại lệ trong đặc tả có test.
- [ ] Kịch bản chấp nhận đạt, có dữ liệu thật hoặc ghi rõ vì sao không có.
- [ ] Ngân sách chốt theo số đo.

**G6. Đánh giá và phát hành**

- [ ] Bộ ca vàng, bộ chấm hai tầng, báo cáo.
- [ ] So sánh phương án; chốt và ghim phiên bản.
- [ ] UI theo cách người dùng làm việc.
- [ ] Rà soát bảo mật; ngưỡng hiệu năng.
- [ ] README, báo cáo đánh giá, phiên bản thư viện, model và dữ liệu.
- [ ] Dựng lại từ đầu trong môi trường sạch, đủ test.

## 15. Những lỗi cần tránh

| Lỗi | Dấu hiệu | Cách tránh |
|---|---|---|
| Viết code trước khi hiểu dữ liệu | Công thức phải sửa nhiều lần, số lệch | Làm G1 đầy đủ, chốt định nghĩa chỉ số trước G2 |
| Join gây fan-out | Tổng hay số đếm lớn hơn thực tế | Tổng hợp về grain trước khi join; test tổng |
| Đáp án test lấy từ chính hệ thống | Test luôn qua dù hệ thống sai | Truy vấn tham chiếu viết tay trên tầng thô |
| Quy tắc chỉ nằm trong prompt | Model thỉnh thoảng vi phạm | Cưỡng chế bằng schema, registry, kiểm tra tự động, test |
| Model tự tính số | Số trong câu trả lời không có nguồn | Code tính, code chép, kiểm tra so mọi số |
| Chọn công nghệ theo cảm nhận | Chi phí cao mà chất lượng không hơn | So trên bộ vàng, cùng điều kiện |
| Chốt ngân sách bằng ước đoán | Timeout thường xuyên hoặc lãng phí | Đo luồng thật rồi mới chốt |
| Tài liệu lệch code | Agent làm theo đặc tả cũ | Cập nhật đặc tả, ADR, TASKS trong cùng PR |
| Tuyên bố xong khi chưa chạy thật | Lỗi lộ ra khi demo | Definition of Done: chạy thật, có số đo |
| UI cho dev thay vì cho người dùng | Người dùng không làm việc được | Tham khảo sản phẩm cùng loại; hỏi người dùng sớm |
| Lỗi chỉ lộ khi dựng sạch | "Máy tôi chạy được" | Dựng lại từ đầu trước phát hành |
| Log chứa dữ liệu nhạy cảm | Traceback lộ nội dung người dùng | Middleware lỗi chung, log chỉ loại lỗi và id |
