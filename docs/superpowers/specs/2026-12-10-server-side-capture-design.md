# Thiết kế: chụp và hướng dẫn khuôn mặt chạy hoàn toàn trên server

Ngày: 2026-12-10 · Cập nhật: 2026-12-11 (độ phân giải do server tự xử lý) · Trạng thái: đề xuất, chưa triển khai

## 1. Mục tiêu

- FE chỉ làm việc của "camera + màn hình": mở camera, gửi luồng ảnh, hiển thị chữ hướng dẫn và kết quả. FE không chạy MediaPipe hay model nào, không tự chọn ảnh.
- Mọi quyết định nằm ở face service:
  - ảnh nào đạt chuẩn;
  - khi nào thu ảnh;
  - ảnh nào được đưa vào model;
  - kết quả enroll / search.
- Face service không lộ ra cho trình duyệt. Chỉ BE của bên tích hợp gọi tới service, xác thực bằng `x-api-key`, giống các service AI khác (ví dụ voiceprint).
- API cùng kiểu với voiceprint:
  - `POST /faces` để đăng ký;
  - `POST /faces/search` để tìm;
  - thêm một cổng stream `WS /faces/stream`.

**Không thuộc phạm vi:**
- Chống giả mạo (liveness / anti-spoofing).
- Nhận ảnh qua URL (`image_urls`).
- WebRTC.
- Rate limit theo user cuối. Việc này do BE bên tích hợp lo.

## 2. Kiến trúc

```
Trình duyệt (FE)            BE bên tích hợp                     Face service
┌──────────────────┐        ┌──────────────────────────┐        ┌──────────────────────────────┐
│ camera → canvas  │  WS    │ xác thực user (auth sẵn có)│  WS    │ mỗi frame: SCRFD → kiểm tra →  │
│ gửi JPEG ───────────────► │ chọn tham số (mode,       │ ─────► │ align → AdaFace (norm)        │
│ hiện guide/result ◄────── │ user_id…) + x-api-key      │ ◄───── │ máy trạng thái WAIT/COLLECT/  │
└──────────────────┘        │ đọc result để xử lý        │        │ MATCH → enroll / search       │
                            │ nghiệp vụ                  │        │ lưu template, log attempt     │
                            └──────────────────────────┘        └──────────────────────────────┘
```

- **Chọn WebSocket thay vì WebRTC:**
  - BE proxy WebSocket dễ, trong khi WebRTC đi UDP thẳng và cần TURN/SFU.
  - Server nhận thẳng ảnh JPEG, chủ động được độ phân giải. Encoder video sẽ tự hạ chất lượng khi mạng yếu.
  - Mỗi lượt quét chỉ vài giây nên lợi thế băng thông của WebRTC không đáng kể.
- **Không có phiên hay token:**
  - Trình duyệt không bao giờ chạm tới service.
  - BE mở WebSocket tới service với header `x-api-key`. Kết quả đi qua BE, nên BE tin được kết quả mà không phải hỏi lại service.

## 3. Danh sách API của service

Mọi endpoint đều yêu cầu header `x-api-key`. Sai hoặc thiếu key thì trả `401 UNAUTHORIZED`, riêng WebSocket thì đóng với mã `4401`.

| Endpoint | Mục đích |
|---|---|
| `WS /faces/stream?mode=enroll\|search&…` | Stream ảnh từ camera, server hướng dẫn rồi tự enroll / search |
| `POST /faces` | Enroll từ ảnh có sẵn (multipart) |
| `POST /faces/search` | Search từ ảnh có sẵn (multipart) |
| `GET /faces` | Liệt kê user đã có mặt: `[{user_id, name, created_at, template_id}]` |
| `DELETE /faces/{user_id}` | Xoá user, template và ảnh đăng ký |

Các endpoint nội bộ phục vụ đánh giá vẫn giữ nguyên: `/api/attempts`, `/api/stats`, `/api/images/…`.

Các route `/api/users…` và `/api/identify` được thay bằng các route `/faces…` ở trên.

`user_id` theo quy tắc đã có: 1–64 ký tự gồm chữ, số và `. _ @ -`, bắt đầu bằng chữ hoặc số. Gửi số nguyên thì server lưu thành chuỗi.

## 4. WebSocket `/faces/stream`

### 4.1 Kết nối (BE → service)

```
wss://<face>/faces/stream?mode=search&top_k=5&user_ids=tyan&user_ids=hieuthuhai
wss://<face>/faces/stream?mode=enroll&user_id=hieuthuhai&name=HIEUTHUHAI&overwrite=false
Header: x-api-key: <key>
```

| Tham số | Mode | Mặc định | Ghi chú |
|---|---|---|---|
| `mode` | cả hai | bắt buộc | `enroll` hoặc `search` |
| `user_id` | enroll | bắt buộc | user chưa có thì tạo mới |
| `name` | enroll | `= user_id` | chỉ dùng khi tạo mới |
| `overwrite` | enroll | `false` | user đã có template mà `false` thì gửi `error FACE_EXISTS` rồi đóng ngay |
| `top_k` | search | `5` | 1–20 |
| `user_ids` | search | tất cả | lặp lại để tìm trong một nhóm; một id tương đương xác minh 1:1 |
| `hints` | cả hai | `false` | `true` thì server gửi gợi ý độ phân giải (mục 4.2). Mặc định không gửi |

Tham số sai thì server gửi `error` với `INVALID_REQUEST`, `INVALID_USER_ID` hoặc `FACE_EXISTS`, rồi đóng với mã `4400`.

### 4.2 Message gửi lên (FE → BE → service)

- Mỗi message là một ảnh JPEG dạng binary, ảnh gốc, không lật gương.
- **Điều khiển nhịp:**
  - FE gửi frame kế tiếp chỉ sau khi đã nhận phản hồi của frame trước, và cách nhau tối thiểu 150 ms.
  - Nếu FE gửi dồn, server chỉ xử lý frame mới nhất và bỏ các frame còn chờ.
- Không có message text bắt buộc nào từ FE. Muốn huỷ thì FE (hoặc BE) đóng kết nối.

#### Kích thước ảnh: server tự xử lý, gợi ý chỉ gửi khi yêu cầu

**Server không bắt FE gửi một kích thước cụ thể.** Ảnh ngang, ảnh dọc, to hay nhỏ đều được nhận và chuẩn hoá ở server (mục 5.1 bước 1). FE gửi sai kích thước không làm hỏng luồng.

| Ảnh nhận được | Server xử lý |
|---|---|
| Cạnh dài ≤ `max_frame_side` (1920) và file ≤ `max_frame_bytes` (300 KB) | Nhận. Server tự thu nhỏ (không phóng to) để xử lý |
| Vượt một trong hai giới hạn | Bỏ frame, không decode. Phản hồi `guide` với `FRAME_TOO_LARGE` |
| `max_bad_frames` (5) frame liên tiếp bị bỏ vì quá lớn hoặc không decode được | Gửi `error FRAME_TOO_LARGE` hoặc `INVALID_IMAGE`, đóng với mã `4400` |
| Không decode được | Bỏ frame, phản hồi `guide` với `INVALID_IMAGE` |

Kích thước ảnh được đọc từ header JPEG **trước khi decode**, để một file nhỏ nhưng khai kích thước khổng lồ (ví dụ 20000×20000) không làm tràn RAM.

**Cấu hình FE mặc định** (không bật `hints`): ảnh gốc của camera, thu nhỏ để cạnh dài ≤ 640, JPEG chất lượng 0.85. Khoảng 40–80 KB một frame.

**Gợi ý độ phân giải: chỉ khi kết nối với `hints=true`.** Khi đó message `ready` và `collect` có thêm trường `resolution: {long_side, quality}`, và server gửi thêm message `type: "resolution"` khi huỷ lượt thu. Không bật `hints` thì message không có trường này, và message `resolution` không bao giờ được gửi.

| Pha | `long_side` | `quality` | Dung lượng ước tính |
|---|---|---|---|
| Hướng dẫn (WAIT) | 320 | 0.6 | ~10–20 KB |
| Thu (COLLECT) | 640 | 0.85 | ~40–80 KB |

Bật `hints` và làm theo thì pha hướng dẫn tốn khoảng 1/4 băng thông: ~75 KB/s thay vì ~300 KB/s. FE bật `hints` mà không làm theo thì vẫn chạy đúng.

**Ruling:** gợi ý tắt mặc định, chỉ gửi khi `hints=true`; server luôn tự chuẩn hoá.
**Lý do:** FE mặc định không thấy gì liên quan đến độ phân giải nên không hiểu nhầm là bắt buộc; ai cần tiết kiệm băng thông thì bật.
**Cái giá nếu sai:** tích hợp mặc định tốn băng thông hơn; trên mạng yếu, hướng dẫn chậm hơn.

**Quy tắc bắt buộc với FE: giữ đúng tỉ lệ của camera.**
- Thu nhỏ cả hai cạnh theo cùng một hệ số. Không vẽ video vào canvas có tỉ lệ khác, ví dụ video 16:9 vào canvas 640×480.
- Ảnh bị kéo méo làm sai góc mặt và lệch embedding. Với enroll, nó làm hỏng luôn mẫu được lưu.
- Server không phát hiện chắc chắn được ảnh méo. Server chỉ ghi `detail` cảnh báo khi tỉ lệ khung khác các tỉ lệ camera phổ biến (4:3, 16:9, 1:1 và bản dọc của chúng, sai số ±3%).

Dữ liệu thật hiện có trong `data/images/` (93 ảnh): 85 ảnh 640×480 (webcam laptop), 8 ảnh 480×640 (điện thoại cầm dọc), file 50–118 KB ở chất lượng 0.9.

### 4.3 Message gửi xuống (service → BE → FE), dạng JSON text

| `type` | Khi nào | Ví dụ |
|---|---|---|
| `ready` | ngay sau khi kết nối hợp lệ | search: `{"type":"ready","mode":"search"}`<br>enroll: `{"type":"ready","mode":"enroll","target":{"cx":0.5,"cy":0.45,"w":0.45,"aspect":1.3}}` |
| `guide` | sau mỗi frame đã xử lý | `{"type":"guide","state":"wait","code":"FAR","message":"Đưa mặt lại gần hơn","box":[0.41,0.30,0.55,0.52]}` |
| `collect` | đủ ổn định, bắt đầu thu | `{"type":"collect"}` |
| `guide` | trong lúc thu | `{"type":"guide","state":"collect","code":"OK","message":"Giữ yên…","progress":0.6}` |
| `resolution` | **chỉ khi `hints=true`**: huỷ lượt thu, quay về hướng dẫn | `{"type":"resolution","resolution":{"long_side":320,"quality":0.6}}`, đi kèm `guide` nêu lý do |
| `processing` | đang chạy match / lưu template | `{"type":"processing"}` |
| `result` | xong; server đóng WS (mã `1000`) | xem mục 6 |
| `error` | lỗi; server đóng WS | `{"type":"error","code":"TIMEOUT","message":"Không lấy được ảnh đạt chuẩn, vui lòng thử lại","main_reason":"DARK"}` |

Ghi chú:
- `box` là toạ độ chuẩn hoá 0–1 của mặt chính trên ảnh gốc, chỉ để FE vẽ khung nếu muốn. Mặt chính là mặt lớn nhất. Nếu FE hiển thị video kiểu gương thì phải lật trục x của `box`.
- `target` (chỉ enroll) là vùng oval người dùng phải đặt mặt vào, xem mục 4.4. Server chấm vị trí và kích thước mặt theo đúng vùng này.
- `progress` trong pha thu chạy từ 0 đến 1, là số frame tốt hiện có chia cho số frame cần.
- `message` là tiếng Việt, FE hiển thị nguyên văn.
- Khi `hints=true`, `ready` và `collect` có thêm `resolution`:
  - `{"type":"ready","mode":"search","resolution":{"long_side":320,"quality":0.6}}`
  - `{"type":"collect","resolution":{"long_side":640,"quality":0.85}}`

  Cả ba message mang gợi ý cùng một dạng, nên FE chỉ cần một dòng: `if (m.resolution) …`.
- `detail` (tuỳ chọn, tiếng Anh, có trong `guide` và `error`) dành cho dev, không hiển thị cho người dùng. Server thêm trường này khi nguyên nhân có thể nằm ở phía FE. Ví dụ:
  - `"frame 320x240: face 60px < min_face_px 80"`: mặt nhỏ vì ảnh gửi lên nhỏ, chứ không phải người dùng đứng xa;
  - `"frame 2560x1440 exceeds max_frame_side 1920"`;
  - `"unusual aspect ratio 1.07, image may be stretched"`.

**Mã `code` trong `guide`:**

| code | message (mặc định) |
|---|---|
| `NO_FACE` | Không thấy khuôn mặt |
| `MULTI` | Chỉ để một người trong khung |
| `EDGE` | Khuôn mặt bị khuất mép khung |
| `FAR` | Đưa mặt lại gần hơn |
| `NEAR` | Lùi ra xa một chút (chỉ enroll) |
| `MOVE_LEFT` | Dịch sang trái (chỉ enroll) |
| `MOVE_RIGHT` | Dịch sang phải (chỉ enroll) |
| `MOVE_UP` | Dịch lên trên (chỉ enroll) |
| `MOVE_DOWN` | Dịch xuống dưới (chỉ enroll) |
| `POSE` | Nhìn thẳng vào camera |
| `DARK` | Thiếu sáng, hãy ra chỗ sáng hơn |
| `BRIGHT` | Quá sáng |
| `BLUR` | Giữ yên |
| `LOW_QUALITY` | Ảnh chưa đủ rõ, giữ yên và nhìn thẳng |
| `INVALID_IMAGE` | Ảnh không hợp lệ |
| `FRAME_TOO_LARGE` | Ảnh không hợp lệ (dev xem `detail`) |
| `OK` | Giữ yên… |

### 4.4 Khung oval hướng dẫn khi enroll

Server sở hữu định nghĩa oval. FE chỉ vẽ theo `target` nhận trong `ready`, không tự đặt vị trí hay kích thước.

`target = {cx, cy, w, aspect}`, cùng định nghĩa với [`guidance.js`](../../../static/js/guidance.js) hiện tại:
- Toạ độ chuẩn hoá 0–1 theo khung **đã lật gương**, tức đúng như hình người dùng nhìn thấy.
- `cx`, `cy`: tâm oval. `cx` theo chiều rộng, `cy` theo chiều cao khung.
- `w`: bề rộng oval, tính theo tỉ lệ chiều rộng khung.
- `aspect`: cao/rộng **tính theo pixel**. Bán kính dọc = bán kính ngang × `aspect`, dù khung ngang hay dọc.

**FE vẽ:**
- Oval vẽ một lần. Vùng ngoài oval làm tối.
- Viền xanh khi `code === "OK"`, đỏ trong mọi trường hợp khác.
- Trong pha thu, một vòng tiến độ quanh oval theo `progress`.
- Vạch răng cưa chỉ chỗ đặt chân tóc là tuỳ chọn, tính từ `target` như `hairlinePath()` hiện tại.

Oval là hình tĩnh nên không bị trễ. Chỉ màu viền, vòng tiến độ và chữ cập nhật theo nhịp phản hồi của server, khoảng 4–6 lần mỗi giây.

**Server chấm** (thay cho `OFF_CENTER` và ngưỡng "60% khung" ở bản trước). Server nhận ảnh **không lật**, nên lật trục x của box trước khi so với `target`, để trái/phải khớp với hình người dùng thấy:
1. `dx` = tâm mặt − `cx` (theo chiều rộng), `dy` = tâm mặt − `cy` (theo chiều cao).
2. Nếu `|dx|` hoặc `|dy|` > `max_offset` (0.08): trục nào lệch nhiều hơn thì báo trục đó.
   - `dx > 0` → `MOVE_LEFT`, `dx < 0` → `MOVE_RIGHT`;
   - `dy > 0` → `MOVE_UP`, `dy < 0` → `MOVE_DOWN`.
3. `ratio` = bề rộng mặt / `w`. `ratio < min_ratio` (0.70) → `FAR`; `ratio > max_ratio` (1.05) → `NEAR`.
4. `min_face_px` vẫn áp dụng sau đó, để mặt luôn đủ pixel cho AdaFace.

**Cần hiệu chỉnh lại:** các ngưỡng 0.70 / 1.05 / 0.08 được chỉnh theo box của MediaPipe (bao quanh 478 điểm mốc). Box của SCRFD to hơn một chút, nhất là phần trán. Khi triển khai phải hiệu chỉnh lại bằng các ảnh trong `data/images/`: chạy cả hai và lấy hệ số quy đổi bề rộng, độ lệch tâm từ box SCRFD sang box MediaPipe.

**Ruling:** `target` nằm trong `[stream.enroll]` của `config.toml`, BE không truyền qua URL.
**Lý do:** mọi client dùng chung một chuẩn ảnh mẫu.
**Cái giá nếu sai:** muốn đổi oval cho một giao diện riêng thì phải sửa config của service.

### 4.5 Thời gian và giới hạn

| Giới hạn | Giá trị | Khi vượt |
|---|---|---|
| Tổng thời gian một kết nối | 60 s | `error TIMEOUT` |
| Không nhận được frame nào | 10 s | `error IDLE` |
| Kết nối đồng thời mỗi API key | 20 | từ chối với mã `4429` |

## 5. Xử lý phía server

### 5.1 Với mỗi frame

1. **Đọc header, decode và chuẩn hoá:**
   - Đọc kích thước từ header JPEG. Vượt `max_frame_side` hoặc `max_frame_bytes` thì trả `FRAME_TOO_LARGE` mà không decode.
   - Decode. Không được thì trả `INVALID_IMAGE`.
   - Thu nhỏ để cạnh dài ≤ `collect_long_side` (640). Ảnh nhỏ hơn giữ nguyên, không phóng to. Mọi bước sau làm trên ảnh đã chuẩn hoá này, nên client gửi to hay nhỏ đều được chấm theo cùng một thang.
   - Trong pha hướng dẫn, SCRFD có thể chạy trên bản thu nhỏ tiếp xuống `guide_long_side` (320) cho nhanh. Box và điểm mốc được quy về toạ độ của ảnh đã chuẩn hoá.
   - Frame đến trễ (ví dụ vẫn ở mức 320 ngay sau khi server gửi `collect`) không bị từ chối. Nó được chấm như mọi frame khác.
2. **SCRFD** cho ra các box, 5 điểm mốc và `det_score`. Bỏ các mặt có `det_score < det_score_min` (0.6).
3. **Bỏ mặt nền:** mặt có chiều rộng nhỏ hơn `background_ratio` (0.6) lần mặt lớn nhất thì bỏ qua.
   - Không còn mặt nào thì trả `NO_FACE`.
   - Còn từ hai mặt trở lên thì trả `MULTI`.
4. **Vị trí và kích thước** (tính trên ảnh đã chuẩn hoá ở bước 1; cách tính ngưỡng pixel xem ghi chú ngay sau danh sách):
   - Box chạm mép khung: `EDGE`.
   - Chiều rộng mặt dưới ngưỡng (enroll 80 px, search 40 px): `FAR`.
   - Riêng enroll: chấm theo oval `target`, trả `MOVE_*`, `FAR` hoặc `NEAR` (mục 4.4).
5. **Góc mặt, ước từ 5 điểm.** Ký hiệu: mắt trái L, mắt phải R, mũi N, miệng trái ML, miệng phải MR; E là trung điểm L–R, M là trung điểm ML–MR.
   - roll = góc của vector L→R so với trục ngang.
   - yaw ≈ asin(clamp(2·d/|L−R|, −1, 1)), với d là khoảng cách có dấu từ N tới đường trung trực của L–R.
   - pitch ≈ hàm hiệu chỉnh của t = |N−E| / |M−E|, so với giá trị trung tính t₀ ≈ 0.55. t₀ và hệ số được hiệu chỉnh bằng một bộ ảnh có nhãn góc, ghi trong test.
   - Vượt ngưỡng thì trả `POSE`:

     | | yaw | pitch | roll |
     |---|---|---|---|
     | enroll | 15° | 15° | 10° |
     | search | 30° | 25° | 25° |

6. **Sáng / nét** đo trên crop mặt đã align (112×112, chuyển sang xám):
   - độ sáng trung bình nằm ngoài khoảng cho phép: `DARK` / `BRIGHT` (enroll 70–200, search 50–220);
   - phương sai Laplacian dưới ngưỡng: `BLUR`. Ngưỡng hiệu chỉnh lại cho crop 112 px, ghi trong test.
7. **AdaFace** chỉ chạy trên frame đã qua các bước trên, cho ra embedding và norm.
   - norm < `min_norm` (15) thì trả `LOW_QUALITY`.
   - Ngược lại thì frame là **OK**.
8. **Kiểm tra liên tục vị trí:** trong pha thu, nếu box mặt chính có IoU < 0.3 so với box của frame OK trước đó, coi frame là không OK (khả năng đổi người hoặc mất dấu).

**Ngưỡng `min_face_px` ở bước 4:**
- **Pha hướng dẫn (WAIT):** quy đổi theo tỉ lệ `cạnh dài của frame / collect_long_side` khi frame nhỏ hơn 640. Nhờ vậy FE làm theo gợi ý 320 không bị báo `FAR` oan, vì ở 320 mặt chỉ còn một nửa số pixel.
- **Pha thu (COLLECT):** tính trên pixel thật, không quy đổi. Mặt đưa vào AdaFace phải thật sự đủ pixel. Vì vậy ảnh gửi lên quá nhỏ tự bị chặn bằng `FAR` kèm `detail` nêu kích thước frame, không cần luật riêng cho ảnh nhỏ. Ví dụ FE gửi 320×240 suốt cả lượt thì enroll (cần mặt ≥ 80 px) gần như không qua được pha thu, và dev thấy lý do trong `detail`.

Bước 7 (AdaFace) chỉ chạy trong pha thu, để mỗi frame hướng dẫn chỉ tốn một lần SCRFD.

**Ruling:** mã `LOW_QUALITY` do vậy chỉ xuất hiện trong pha thu.
**Lý do:** hướng dẫn phải nhẹ và nhanh.
**Cái giá nếu sai:** người dùng có thể vào pha thu rồi bị huỷ vì norm thấp.

### 5.2 Máy trạng thái của một kết nối

```
        frame OK liên tục ≥ settle_ms                    đủ min_frames và ≥ collect_ms
WAIT ───────────────────────────────────► COLLECT ─────────────────────────────────► MATCH ──► result
 ▲   gửi collect (+ gợi ý tăng nếu hints)   │                                         │
 │                                          │ mất OK > lose_ms, hoặc MULTI,            │ kiểm tra cùng người
 └──────────────────────────────────────────┤ hoặc quá collect_max_ms mà thiếu frame   │ không đạt
  guide lý do (+ resolution giảm nếu hints)  └─────────────────────────────────────────┘
```

| Tham số | enroll | search |
|---|---|---|
| `settle_ms`: thời gian phải OK liên tục trước khi thu | 1000 | 300 |
| `collect_ms`: thời gian thu tối thiểu | 1500 | 1000 |
| `collect_max_ms`: thời gian thu tối đa | 3000 | 2500 |
| `lose_ms`: cho phép mất OK tạm thời | 200 | 300 |
| `min_frames`: số frame OK tối thiểu | 3 | 3 |

**Trong COLLECT:**
- Frame OK được giữ lại cùng embedding và norm.
- Frame không OK bị bỏ, nhưng không làm huỷ lượt thu nếu thời gian mất OK chưa quá `lose_ms`.
- Có `MULTI` thì huỷ ngay.

**Kiểm tra cùng người**, chạy trước khi MATCH:
1. Lấy frame có norm cao nhất làm mốc.
2. Frame nào có cosine với mốc nhỏ hơn `consistency_min` (0.5) thì loại.
3. Nếu số frame bị loại ≥ 2, hoặc ≥ 1/3 tổng số frame, thì huỷ lượt thu, kèm `guide` với code `MULTI`.
4. Nếu sau khi loại còn ít hơn `min_frames` thì tiếp tục thu, cho tới `collect_max_ms`.

**MATCH:**
- Lấy `top_k_frames` (3) frame có norm cao nhất, tính trung bình embedding rồi chuẩn hoá.
- **search:** tính cosine với template hiện hành của mọi user, hoặc chỉ của `user_ids` nếu có truyền.
  - `matched` là user có điểm cao nhất, nếu điểm đó ≥ `threshold`.
  - Ghi log một attempt chưa gắn nhãn với **điểm số của mọi user**, để thống kê không bị lệch khi có lọc `user_ids`.
- **enroll:** tạo user nếu chưa có, rồi lưu template (thay template cũ nếu `overwrite`). Lưu các frame đã dùng vào `enroll_frames`.
- Ảnh lưu lại: frame tốt nhất của mỗi attempt, và các frame dùng để enroll, đều là ảnh đã chuẩn hoá ở bước 1 (cạnh dài ≤ 640).

Các giá trị trên đặt trong `config.toml`, tách theo hai nhóm `[stream.enroll]` và `[stream.search]`.

## 6. Định dạng kết quả

Dùng chung cho message WebSocket `result` và response của các API REST. Bản REST không có trường `"type"`.

**search: khớp**
```json
{
  "type": "result",
  "mode": "search",
  "search_id": 128,
  "status": "matched",
  "matched": { "user_id": "hieuthuhai", "name": "HIEUTHUHAI", "score": 0.67 },
  "threshold": 0.4,
  "results": [
    { "user_id": "hieuthuhai", "name": "HIEUTHUHAI", "score": 0.67 },
    { "user_id": "tyan", "name": "Tyan", "score": 0.08 }
  ],
  "quality": { "frames_used": 3, "norm": 27.4 }
}
```

**search: không khớp:** giống trên, nhưng `"status": "no_match"` và `"matched": null`.

**enroll: thành công**
```json
{
  "type": "result",
  "mode": "enroll",
  "status": "enrolled",
  "user_id": "hieuthuhai",
  "name": "HIEUTHUHAI",
  "created": true,
  "template_id": 42,
  "quality": { "frames_used": 3, "norm": 29.1 }
}
```

**Thất bại khi dùng REST** (ảnh upload không đủ chuẩn, HTTP 422):
```json
{ "status": "failed", "code": "NOT_ENOUGH_GOOD_FRAMES", "main_reason": "NO_FACE",
  "message": "Không đủ ảnh tốt, vui lòng quét lại (Không thấy rõ khuôn mặt)",
  "frames": [ { "index": 0, "accepted": false, "code": "NO_FACE", "message": "Không thấy rõ khuôn mặt" } ] }
```

Với WebSocket, thất bại được báo bằng message `error` (mục 4.3). Khi bị timeout, `main_reason` là lý do xuất hiện nhiều nhất trong các frame.

## 7. API REST

```bash
# Enroll từ ảnh có sẵn (2–8 ảnh)
curl -X POST https://<face>/faces -H 'x-api-key: …' \
  -F 'user_id="hieuthuhai"' -F 'name="HIEUTHUHAI"' -F 'overwrite="false"' \
  -F 'images=@1.jpg' -F 'images=@2.jpg' -F 'images=@3.jpg'

# Search từ ảnh có sẵn
curl -X POST https://<face>/faces/search -H 'x-api-key: …' \
  -F 'top_k="5"' -F 'user_ids="tyan"' -F 'user_ids="hieuthuhai"' \
  -F 'images=@q1.jpg' -F 'images=@q2.jpg' -F 'images=@q3.jpg'

# Liệt kê / xoá
curl https://<face>/faces -H 'x-api-key: …'
curl -X DELETE https://<face>/faces/hieuthuhai -H 'x-api-key: …'
```

- Ảnh upload đi qua đúng các bước 5.1 (theo ngưỡng của mode), bước kiểm tra cùng người, rồi MATCH. Không áp dụng máy trạng thái theo thời gian.
- Enroll với `overwrite=false` khi user đã có template thì trả `409 FACE_EXISTS`.

## 8. Mã lỗi

| HTTP / WS close | `code` | Khi nào |
|---|---|---|
| 401 / 4401 | `UNAUTHORIZED` | sai hoặc thiếu `x-api-key` |
| 404 | `USER_NOT_FOUND` | xoá user không tồn tại |
| 409 / 4409 | `FACE_EXISTS` | enroll với `overwrite=false` khi user đã có mặt |
| 422 / 4400 | `INVALID_USER_ID`, `INVALID_NAME`, `INVALID_REQUEST`, `TOO_MANY_IMAGES` | tham số sai |
| 422 / 4400 | `FRAME_TOO_LARGE`, `INVALID_IMAGE` | REST: ảnh upload vượt giới hạn hoặc hỏng. WS: `max_bad_frames` frame liên tiếp như vậy |
| 422 | `NOT_ENOUGH_GOOD_FRAMES` | REST: ảnh upload không đủ chuẩn |
| 4408 | `TIMEOUT`, `IDLE` | WebSocket: quá thời gian |
| 4429 | `TOO_MANY_CONNECTIONS` | vượt giới hạn kết nối đồng thời |

Mọi lỗi đều có body hoặc message dạng `{code, message}`, trong đó `message` viết bằng tiếng Việt.

## 9. Mẫu tích hợp

### 9.1 FE (~30 dòng, không cần thư viện)

```js
video.srcObject = await navigator.mediaDevices.getUserMedia({
  video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false,
});
await video.play();

const ws = new WebSocket(`${BE_WS}/face/stream?mode=search`);   // endpoint của BE, auth theo cách sẵn có
ws.binaryType = "arraybuffer";
let longSide = 640, quality = 0.85, waiting = false;           // cấu hình mặc định, không cần đổi

ws.onmessage = e => {
  const m = JSON.parse(e.data);
  if (m.message) hint.textContent = m.message;
  if (m.type === "result") showResult(m);
  if (m.type === "error") showError(m);
  waiting = false;
};

const timer = setInterval(() => {
  const vw = video.videoWidth, vh = video.videoHeight;
  if (waiting || !vw || ws.readyState !== WebSocket.OPEN) return;
  const s = Math.min(1, longSide / Math.max(vw, vh));          // chỉ thu nhỏ, giữ đúng tỉ lệ camera
  canvas.width = Math.round(vw * s); canvas.height = Math.round(vh * s);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob(b => { waiting = true; ws.send(b); }, "image/jpeg", quality);
}, 150);
ws.onclose = () => clearInterval(timer);
```

- **Tuỳ chọn tiết kiệm băng thông:** BE nối với service bằng `hints=true`, và FE thêm một dòng trong `onmessage`:
  ```js
  if (m.resolution) ({ long_side: longSide, quality } = m.resolution);
  ```
- Video hiển thị có thể lật gương bằng CSS. Ảnh vẽ lên canvas để gửi thì **không** lật.
- Khung chứa video nên đặt `aspect-ratio` theo `videoWidth / videoHeight` để `box` và oval vẽ khớp với hình, như [`capture.js`](../../../static/js/capture.js) đang làm.

**Thêm cho enroll: vẽ oval** (~20 dòng, chuyển từ `_draw()` trong `capture.js`). Lưu `target` khi nhận `ready`, rồi gọi `drawOval(m.code === "OK", m.progress || 0)` sau mỗi `guide`:

```js
let target = null;                     // trong onmessage: if (m.type === "ready") target = m.target;
function drawOval(ok, progress) {
  if (!target) return;
  const W = overlay.width = overlay.clientWidth, H = overlay.height = overlay.clientHeight;
  const ctx = overlay.getContext("2d");
  const cx = target.cx * W, cy = target.cy * H, rx = target.w * W / 2, ry = rx * target.aspect;
  ctx.fillStyle = "rgba(0,0,0,0.45)";                         // làm tối ngoài oval
  ctx.beginPath(); ctx.rect(0, 0, W, H); ctx.ellipse(cx, cy, rx, ry, 0, 0, 2 * Math.PI, true); ctx.fill("evenodd");
  ctx.lineWidth = 4; ctx.strokeStyle = ok ? "#22c55e" : "#ef4444";
  ctx.beginPath(); ctx.ellipse(cx, cy, rx, ry, 0, 0, 2 * Math.PI); ctx.stroke();
  if (progress > 0) {                                          // vòng tiến độ khi thu
    ctx.lineWidth = 8; ctx.strokeStyle = "#22c55e";
    ctx.beginPath(); ctx.ellipse(cx, cy, rx + 10, ry + 10, 0, -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * progress); ctx.stroke();
  }
}
```

`overlay` là canvas đặt chồng lên video, cùng kích thước hiển thị. Oval vẽ theo toạ độ đã lật gương, nên khớp với video lật bằng CSS.

### 9.2 BE proxy (Node, ~25 dòng)

```js
wss.on("connection", async (client, req) => {
  const user = await authenticate(req);                       // auth sẵn có
  if (!user) return client.close(4401);
  const mode = new URL(req.url, "http://x").searchParams.get("mode");
  const q = mode === "enroll"
    ? `mode=enroll&user_id=${encodeURIComponent(user.id)}&name=${encodeURIComponent(user.name)}&overwrite=true`
    : `mode=search&top_k=5`;
  const face = new WebSocket(`${FACE_WS}/faces/stream?${q}`, { headers: { "x-api-key": FACE_API_KEY } });
  face.binaryType = "arraybuffer";
  client.on("message", d => face.readyState === 1 && face.send(d));
  face.on("message", d => {
    const m = JSON.parse(d);
    if (m.type === "result") handleBusiness(user, m);        // kết quả tin được
    client.send(d.toString());
  });
  client.on("close", () => face.close());
  face.on("close", code => client.close(code));
});
```

Reverse proxy hoặc load balancer phía BE phải cho phép nâng cấp kết nối WebSocket (header `Upgrade`). Nên đặt timeout tối thiểu 90 s.

## 10. Cấu hình service (`config.toml`)

```toml
api_keys = []            # hoặc biến môi trường FACE_API_KEYS (phân cách bằng dấu phẩy); không commit key thật
threshold = 0.4
min_norm = 15.0
top_k_frames = 3
consistency_min = 0.5
max_frame_bytes = 300000
max_frame_side = 1920     # cạnh dài tối đa, đọc từ header trước khi decode
max_bad_frames = 5        # số frame quá lớn / hỏng liên tiếp trước khi đóng kết nối
collect_long_side = 640   # server chuẩn hoá mọi frame về cạnh dài ≤ giá trị này; cũng là gợi ý cho pha thu
collect_quality = 0.85    # gợi ý cho pha thu
guide_long_side = 320     # gợi ý cho pha hướng dẫn; SCRFD hướng dẫn có thể chạy ở mức này
guide_quality = 0.6
stream_timeout_s = 60
stream_idle_s = 10
max_connections_per_key = 20

[stream.enroll]
target = { cx = 0.5, cy = 0.45, w = 0.45, aspect = 1.3 }   # oval, gửi cho FE trong ready (mục 4.4)
max_offset = 0.08         # lệch tâm tối đa so với oval
min_ratio = 0.70          # bề rộng mặt / bề rộng oval
max_ratio = 1.05
settle_ms = 1000
collect_ms = 1500
collect_max_ms = 3000
lose_ms = 200
min_frames = 3
min_face_px = 80
max_yaw = 15
max_pitch = 15
max_roll = 10

[stream.search]
settle_ms = 300
collect_ms = 1000
collect_max_ms = 2500
lose_ms = 300
min_frames = 3
min_face_px = 40
max_yaw = 30
max_pitch = 25
max_roll = 25
```

## 11. Thay đổi so với code hiện tại

| Hạng mục | Hiện tại | Sau khi đổi |
|---|---|---|
| Hướng dẫn và chọn frame | MediaPipe + `guidance.js` / `capture.js` trên trình duyệt | Python trên server (mục 5); bỏ MediaPipe và `static/vendor/tasks-vision` |
| Kiểm tra chất lượng | `app/pipeline/quality.py` trên ảnh upload | Mở rộng thêm góc mặt, sáng/nét, kiểm tra cùng người; dùng chung cho REST và stream |
| Route | `/api/users…`, `/api/identify` | `/faces`, `/faces/search`, `DELETE /faces/{user_id}`, `WS /faces/stream` |
| Xác thực | Không có | `x-api-key` trên mọi route, trừ trang tĩnh và `/api/health` |
| Khung oval enroll | FE tự định nghĩa trong `guidance.js`, tự chấm | Server định nghĩa (`target` trong `ready`) và chấm; FE chỉ vẽ (mục 4.4) |
| Format kết quả | `matched_user_id`, `top5` | `status`, `matched`, `results` (mục 6) |
| Trang demo `enroll` / `identify` | Gọi `/api/...` cùng origin | Dùng `WS /faces/stream` (xem ghi chú dưới) |
| Trang Thống kê, `/api/attempts`, `/api/stats` | Như cũ | Giữ nguyên; attempt từ stream được log như attempt từ `/api/identify` |

**Ruling: trang demo nội bộ.** Trình duyệt không gửi được `x-api-key` khi mở WebSocket.
- Khi `demo_mode = true` (mặc định `false`), service chấp nhận kết nối không có key từ chính origin của nó. Mặc định `false` là để production không lộ cổng này.
- **Cái giá nếu sai:** bật `demo_mode` trên máy mở ra mạng là ai trong mạng cũng dùng được service.

## 12. Kiểm thử

- **Unit:**
  - ước góc mặt từ 5 điểm, trên bộ điểm mốc tổng hợp có yaw/pitch/roll đã biết;
  - sáng/nét trên crop;
  - chấm theo oval: lật trục x đúng chiều (mặt lệch sang phải trên hình gương → `MOVE_LEFT`), trục lệch nhiều hơn được ưu tiên, `FAR`/`NEAR` theo `min_ratio`/`max_ratio`, ảnh ngang và dọc;
  - chuẩn hoá ảnh: ảnh ngang 640×480, ảnh dọc 480×640, ảnh 1280×720 bị thu về 640×360, ảnh 320×240 giữ nguyên;
  - giới hạn ảnh: file > 300 KB, cạnh dài > 1920, và một JPEG nhỏ khai header 20000×20000 đều bị từ chối mà không decode;
  - `detail` khi mặt nhỏ do frame nhỏ, và khi tỉ lệ khung bất thường;
  - kiểm tra cùng người với embedding giả lập (hai nhóm vector);
  - máy trạng thái với chuỗi kết quả frame có dấu thời gian giả lập: settle, lỗi ngắn, lỗi dài, MULTI, hết `collect_max_ms`, timeout, idle.
- **API:**
  - REST `/faces`, `/faces/search`: `user_ids`, `top_k`, `overwrite` / `FACE_EXISTS`, 401 khi thiếu key;
  - WebSocket qua `TestClient.websocket_connect` với pipeline giả: thứ tự message `ready → guide… → collect → … → result`, `ready` của enroll có `target` lấy từ config còn của search thì không, đóng với mã đúng;
  - mặc định không có trường `resolution` và không có message `resolution`; với `hints=true` thì có ở `ready`, `collect` và khi huỷ thu;
  - client bỏ qua mọi gợi ý, gửi 640×480 suốt lượt, vẫn ra `result`;
  - `max_bad_frames` frame quá lớn liên tiếp thì đóng `4400` với `FRAME_TOO_LARGE`.
- **Trình duyệt:** Chrome headless với camera giả (file y4m), đi qua trang demo stream. Kiểm tra chữ hướng dẫn, kết quả, cả khi có và không có `hints=true`.

## 13. Việc để người triển khai quyết định

- Cách tổ chức module (ví dụ `app/stream/session.py` cho máy trạng thái, `app/pipeline/pose.py`).
- Chạy SCRFD ở `det_size` 320 cho frame hướng dẫn, nếu đo thấy cần.
- Cách lập lịch GPU giữa nhiều kết nối: hàng đợi chung, hoặc gộp batch theo khoảng thời gian ngắn.
