# Face Recognition Eval

Demo trên trình duyệt để đo độ chính xác nhận diện khuôn mặt:

- Trình duyệt chỉ mở camera và gửi liên tục ảnh JPEG qua WebSocket `/faces/stream`. Server chạy SCRFD-10G, tự hướng dẫn người dùng (oval, tư thế, độ sáng, độ nét), tự chọn frame và chạy AdaFace IR-101 WebFace12M (ONNX), lưu một template cho mỗi người.
- Đăng ký kiểm tra chặt (mặt trong oval do server gửi xuống, nhìn thẳng). Nhận diện kiểm tra lỏng: mặt ở đâu trong khung cũng được, ngồi xa/gần, hơi nghiêng. Mỗi kết nối cho một kết quả.
- Mỗi lần quét nhận diện được ghi log **chưa gắn nhãn**. Gắn nhãn đúng ở trang Thống kê; FAR, FRR, EER và FTA chỉ tính từ các lần đã gắn nhãn.

Thiết kế: [docs/superpowers/specs/2026-12-10-face-recognition-eval-design.md](docs/superpowers/specs/2026-12-10-face-recognition-eval-design.md),
phần hướng dẫn chạy trên server: [docs/superpowers/specs/2026-12-10-server-side-capture-design.md](docs/superpowers/specs/2026-12-10-server-side-capture-design.md)

## Cài đặt

Cần có: Python 3.10, [uv](https://docs.astral.sh/uv/), Node 18 trở lên (để chạy test JS và `npm pack`), curl.
GPU NVIDIA là tuỳ chọn. Nếu không có GPU, onnxruntime tự chuyển sang CPU.
CUDA 12 và cuDNN 9 được cài qua pip (`onnxruntime-gpu[cuda,cudnn]`) vào `.venv` và nạp bằng `ort.preload_dlls()`, nên máy chỉ cần driver NVIDIA, không cần cài CUDA/cuDNN hệ thống.

```bash
uv sync --group dev                                     # tự tạo .venv; thư viện chạy + test
bash scripts/fetch_models.sh                            # models/det_10g.onnx + tests/assets/t1.jpg
uv run --group export python scripts/export_adaface.py  # export AdaFace → models/adaface_ir101_wf12m.onnx (~260 MB)
bash scripts/fetch_vendor.sh                            # Chart.js → static/vendor/
```

Nhóm `export` kéo về torch, transformers và một số gói khác, chỉ cần cho bước export.
Script in ra `max diff` giữa PyTorch và ONNX, và báo lỗi nếu giá trị này ≥ 1e-4.
Lần `uv run` thường sau đó sẽ đồng bộ lại về nhóm mặc định và gỡ các gói export. Điều này là bình thường.

## Chạy

```bash
uv run uvicorn app.main:app --port 8000
```

Mở http://localhost:8000. Trình duyệt chỉ cho dùng camera trên `localhost` hoặc HTTPS.

**Auth.** Mọi route trừ file tĩnh, `/api/health` và `POST /auth/login` cần header `Authorization: Bearer <key>`
(header `x-api-key` cũ không còn được chấp nhận). Cấu hình qua biến môi trường, chép `.env.example` thành `.env` rồi điền:

- `FACE_API_KEY`: key (nhiều key thì phân tách bằng dấu phẩy) (ghi đè `api_keys` trong `config.toml`). Không commit key thật.
  Key chỉ gồm chữ, số và `!#$%&'*+-.^_`|~` (không có `/`, `=`, dấu cách) vì trang demo gửi nó qua WebSocket subprotocol;
  tạo bằng `python -c 'import secrets; print(secrets.token_urlsafe(32))'`. Key sai dạng → server báo lỗi khi khởi động.
- `FACE_ADMIN_USER`, `FACE_ADMIN_PASSWORD`: tài khoản admin của các trang demo. Chỉ đọc từ môi trường, không đặt trong `config.toml`.

Server tự đọc `.env` cạnh `config.toml` (biến môi trường thật được ưu tiên hơn), nên chỉ cần `uv run uvicorn app.main:app --port 8000`.
Mở trang demo sẽ thấy form đăng nhập; đăng nhập đúng thì `POST /auth/login` trả về key (đầu tiên) trong `FACE_API_KEY`,
trang lưu key trong `sessionStorage` (mất khi đóng tab) và tự gửi `Authorization: Bearer` cho mọi request.
Trình duyệt không đặt được header khi mở WebSocket, nên trang demo gửi key qua subprotocol `bearer, <key>`;
client khác gửi header `Authorization` như bình thường. Thiếu tài khoản admin hoặc key → đăng nhập trả 503 `LOGIN_DISABLED`.
`/api/health` cho biết đang chạy bằng `CUDAExecutionProvider` hay `CPUExecutionProvider`.

Cấu hình nằm trong `config.toml`. `threshold` (0.4) và `min_norm` (15) chỉ là giá trị khởi điểm, hãy chỉnh lại khi đã có dữ liệu.
Các ngưỡng hướng dẫn (`[stream.enroll]`, `[stream.search]`, `pitch_offset`) được hiệu chỉnh bằng
`uv run python scripts/calibrate_stream.py` trên ảnh trong `data/images/`.
Dữ liệu lưu trong `data/` (`app.db` và ảnh). Muốn làm lại từ đầu: dừng server rồi xoá `data/`.

## Test

```bash
uv run pytest                      # Python: config, frame, pose, assess, state machine, REST, WebSocket, metrics, DB
node --test tests_js/*.test.mjs    # JS: kích thước frame, oval, kết luận ĐÚNG/SAI
uv run --no-project --with playwright python scripts/smoke_stream.py   # Chrome headless + camera giả, đăng ký rồi nhận diện
```

Các test gắn marker `models` sẽ được bỏ qua nếu thiếu file trong `models/` hoặc `tests/assets/`.
Test `test_real_detect_and_embed` dùng model thật, giúp phát hiện lỗi tiền xử lý như căn chỉnh sai.

Phần camera kiểm tra bằng tay (đăng nhập admin trước):

- **Đăng ký:** oval do server gửi; mặt lệch phải trên màn hình (đã lật gương) → "Dịch sang trái"; quá xa/gần, quay đầu, thiếu sáng → thông báo tương ứng; khi đạt, oval xanh và vòng tiến độ đầy rồi trả kết quả.
- **Nhận diện:** ngồi lệch khung, xa hơn, quay đầu khoảng 20° → vẫn nhận ra; người thứ hai ngồi cạnh → "Chỉ để một người trong khung"; người ngồi phía sau (mặt nhỏ hơn 0.6 lần mặt chính) bị bỏ qua.
- **Lỗi:** dừng server giữa chừng → trang báo mất kết nối và hiện nút "Quét lại".

## API

Chi tiết (tham số, thông điệp, mã lỗi, mẫu tích hợp) ở [spec server-side capture](docs/superpowers/specs/2026-12-10-server-side-capture-design.md). Lỗi luôn có dạng `{code, message, detail?}`. Mọi route cần `Authorization: Bearer <key>` (trừ `/api/health` và `POST /auth/login`).

| Method | Path | Gửi lên | Trả về |
|---|---|---|---|
| WS | `/faces/stream?mode=enroll&user_id=…&name=…&overwrite=false` hoặc `?mode=search&top_k=5&user_ids=…` | ảnh JPEG nhị phân, lần lượt | `ready`, `guide`…, `collect`, `processing`, `result`; lỗi trước khi mở socket là HTTP `401/409/422/429` |
| POST | `/faces` | multipart `user_id`, `name?`, `overwrite?`, `images` lặp lại (≤ 8) | `{mode, status:"enrolled", user_id, name, created, template_id, quality}`; `409 FACE_EXISTS`; `422` |
| POST | `/faces/search` | multipart `images`, `top_k?`, `user_ids?` lặp lại | `{mode, search_id, status:"matched"\|"no_match", matched, threshold, results, quality}`; `422 NOT_ENOUGH_GOOD_FRAMES` |
| GET | `/faces` | — | `[{user_id, name, created_at, template_id}]` |
| DELETE | `/faces/{user_id}` | — | `204`; `404 USER_NOT_FOUND` |
| GET/PATCH | `/api/attempts`, `/api/attempts/{id}` | PATCH `{"true_user_id": "user_123" \| null}`, `{"labeled": false}`, `{"excluded": true}` | dùng cho trang Thống kê |
| GET | `/api/stats?target_far=0.01&threshold=0.4` | — | FAR, FRR, EER, FTA… |

Chỉ kiểm tra trường bắt buộc có mặt (thiếu → `422 INVALID_REQUEST`); giá trị được đọc dễ dãi, trường lạ bị bỏ qua.
`user_id` là chuỗi bất kỳ do hệ thống gọi tới cấp; ảnh đăng ký lưu theo hash của `user_id`, không dùng `user_id` làm đường dẫn.

DB tạo bởi bản cũ (bảng `persons`, id số) được tự chuyển khi khởi động: `user_id` = id cũ dạng chuỗi (`"4"`), giữ nguyên template và log.

## Quy trình đánh giá gợi ý

1. Ở trang **Đăng ký**, nhập `user_id` + tên rồi đăng ký mỗi người một lần, đủ sáng, nhìn thẳng.
2. Ở trang **Nhận diện**, bấm "Bắt đầu nhận diện" và chạy **ít nhất 10 phiên mỗi người**, đổi điều kiện mỗi lần: ánh sáng, xa/gần, đeo kính, thời điểm khác nhau. Không cần chọn trước ai đang test.
3. Dùng **ít nhất 3 người lạ** (không đăng ký). Đây là nguồn điểm impostor chính để đo FAR.
4. Ở trang **Thống kê**, bật "Chỉ hiện lần quét chưa gắn nhãn" và gắn nhãn từng lần: chọn đúng người, hoặc "Người lạ". Lần chưa gắn nhãn không tính vào thống kê. Nên gắn nhãn ngay sau mỗi buổi test, khi còn nhớ ai đã ngồi trước camera.
5. Ở trang **Thống kê**:
   - Xem histogram genuine và impostor tách nhau đến đâu.
   - Đọc EER và ngưỡng tại FAR mục tiêu.
   - Sửa nhãn sai, loại các lần quét hỏng.
6. Chú ý cảnh báo cỡ mẫu. Với N điểm impostor, không đo được FAR thấp hơn khoảng 1/N.
7. Thống kê tính theo **từng lần quét** (một kết nối = một lần quét). Lần quét hết giờ mà không lấy được ảnh tốt được ghi là bị từ chối (FTA) kèm lý do chính.

Lưu ý:
- Đăng ký lại một người sẽ thay template của họ. Các lần quét dùng template cũ được đánh dấu "template cũ" và bị loại khỏi thống kê.
- Xoá một người thì mọi lần quét của người đó bị loại khỏi thống kê.

## Deploy bằng systemd

Tạo `/etc/systemd/system/face-recognition.service` (giả định repo ở `/home/ubuntu/face-recognition`, chạy HTTP port 8000; sửa đường dẫn/port cho đúng):

```ini
[Unit]
Description=Face Recognition API Service
After=network.target

[Service]
Type=simple
User=ubuntu
Group=ubuntu
WorkingDirectory=/home/ubuntu/face-recognition
Environment="PATH=/home/ubuntu/face-recognition/.venv/bin:/usr/bin:/bin"
ExecStart=/home/ubuntu/face-recognition/.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal
SyslogIdentifier=face-recognition

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now face-recognition
journalctl -u face-recognition -f
curl http://localhost:8000/api/health   # phải thấy CUDAExecutionProvider
```

Service gọi thẳng `.venv/bin/uvicorn` (không qua `uv run`), nên sau `git pull` cần chạy `uv sync` rồi `sudo systemctl restart face-recognition`.
Chạy HTTP thì trình duyệt ở máy khác không mở được camera; cần proxy HTTPS phía trước (và đổi `--host` thành `127.0.0.1`) hoặc thêm `--ssl-keyfile/--ssl-certfile`.

## Cấu trúc

```
app/            FastAPI (api.py), SQLite (db.py), matcher, metrics, config
app/pipeline/   SCRFD, nhận frame (frame.py), tư thế (pose.py), kiểm tra từng frame (assess.py), AdaFace, ảnh upload (batch.py)
app/stream/     máy trạng thái WAIT/COLLECT (session.py), WebSocket /faces/stream (ws.py)
static/         các trang HTML/JS (không cần build); js/facestream.js là client WebSocket
scripts/        tải model và thư viện frontend, export ONNX, hiệu chỉnh ngưỡng, smoke test trình duyệt
tests/          pytest;  tests_js/  node --test
```

Dự án **không** dùng gói pip `insightface`, vì bản 2.x kéo theo `onnxruntime` bản CPU, xung đột với `onnxruntime-gpu`.
Phần giải mã SCRFD và căn chỉnh 5 điểm (theo template ArcFace) được viết riêng trong `app/pipeline/`.

## Giấy phép

- Weights AdaFace (`minchul/cvlface_adaface_ir101_webface12m`) huấn luyện trên WebFace12M, **chỉ dùng cho nghiên cứu**. Kiểm tra giấy phép trước khi dùng thương mại.
- `det_10g.onnx` (insightface buffalo_l) cũng chỉ cho phép dùng nghiên cứu, phi thương mại.
- Chart.js (MIT).
