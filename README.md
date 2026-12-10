# Face Recognition Eval

Demo trên trình duyệt để đo độ chính xác nhận diện khuôn mặt:

- MediaPipe hướng dẫn người dùng đặt mặt vào khung. Khi mặt đã ổn định, trình duyệt gửi 5 frame cách nhau lên server.
- Server chạy SCRFD-10G và AdaFace IR-101 WebFace12M (ONNX), lưu một template cho mỗi người.
- Đăng ký kiểm tra chặt (mặt trong oval, nhìn thẳng). Nhận diện kiểm tra lỏng: mặt ở đâu trong khung cũng được, ngồi xa/gần, hơi nghiêng; hệ thống tự thử lại đến khi nhận ra.
- Mỗi lần gửi ảnh nhận diện được ghi log **chưa gắn nhãn**. Gắn nhãn đúng ở trang Thống kê; FAR, FRR, EER và FTA chỉ tính từ các lần đã gắn nhãn.

Thiết kế: [docs/superpowers/specs/2026-12-10-face-recognition-eval-design.md](docs/superpowers/specs/2026-12-10-face-recognition-eval-design.md)

## Cài đặt

Cần có: Python 3.10, [uv](https://docs.astral.sh/uv/), Node 18 trở lên (để chạy test JS và `npm pack`), curl.
GPU NVIDIA là tuỳ chọn. Nếu không có GPU, onnxruntime tự chuyển sang CPU.

```bash
uv sync --group dev                                     # thư viện chạy + test
bash scripts/fetch_models.sh                            # models/det_10g.onnx + tests/assets/t1.jpg
uv run --group export python scripts/export_adaface.py  # export AdaFace → models/adaface_ir101_wf12m.onnx (~260 MB)
bash scripts/fetch_vendor.sh                            # MediaPipe tasks-vision, face_landmarker.task, Chart.js → static/vendor/
```

Nhóm `export` kéo về torch, transformers và một số gói khác, chỉ cần cho bước export.
Script in ra `max diff` giữa PyTorch và ONNX, và báo lỗi nếu giá trị này ≥ 1e-4.
Lần `uv run` thường sau đó sẽ đồng bộ lại về nhóm mặc định và gỡ các gói export. Điều này là bình thường.

## Chạy

```bash
uv run uvicorn app.main:app --port 8000
```

Mở http://localhost:8000. Trình duyệt chỉ cho dùng camera trên `localhost` hoặc HTTPS.
`/api/health` cho biết đang chạy bằng `CUDAExecutionProvider` hay `CPUExecutionProvider`.

Cấu hình nằm trong `config.toml`. `threshold` (0.4) và `min_norm` (15) chỉ là giá trị khởi điểm, hãy chỉnh lại khi đã có dữ liệu.
Dữ liệu lưu trong `data/` (`app.db` và ảnh). Muốn làm lại từ đầu: dừng server rồi xoá `data/`.

## Test

```bash
uv run pytest                      # Python: config, tiền xử lý, detector, pipeline, metrics, DB, API
node --test tests_js/*.test.mjs    # JS: logic hướng dẫn, kết luận ĐÚNG/SAI
```

Các test gắn marker `models` sẽ được bỏ qua nếu thiếu file trong `models/` hoặc `tests/assets/`.
Test `test_real_same_face_scores_higher_than_other` dùng model thật, giúp phát hiện lỗi tiền xử lý như căn chỉnh sai.

Phần camera không có unit test. Cần tự kiểm tra bằng tay:

Trang **Đăng ký**:

- **Vạch chân tóc:** trong oval có vạch răng cưa chữ V; đặt chân tóc lên vạch thì mặt vừa cỡ và đúng độ cao.
- **Người phía sau:** người ở xa phía sau (mặt nhỏ hơn 0.6 lần mặt chính) không làm hiện "Chỉ một người trong khung".
- **Hướng dẫn:**
  - Không có mặt → "Đưa khuôn mặt vào khung".
  - Mặt lệch sang trái màn hình → "Dịch sang phải".
  - Quá gần, quá xa hoặc quay đầu → thông báo tương ứng.
  - Thông báo không nhấp nháy.
- **Chụp:** khi đạt, oval chuyển xanh và vòng tiến độ đầy sau khoảng 1 giây. Quay đi giữa chừng thì tiến độ quay về 0.
- **Gửi ảnh:** mỗi lần quét chỉ gửi đúng 1 request, tối đa 5 frame (xem DevTools → Network). Ảnh gửi đi không bị lật.
- **Lỗi:** dừng server thì trang hiện thông báo lỗi và nút "Quét lại".

Trang **Nhận diện**:

- Ngồi lệch khung, xa hơn một chút hoặc quay đầu khoảng 20° → vẫn nhận ra, không có oval hay yêu cầu dịch chuyển.
- Người ngồi phía sau (mặt nhỏ hơn 0.6 lần mặt chính, `background_ratio`) bị bỏ qua, vẫn nhận diện bình thường.
- Người thứ hai ngồi cạnh, cùng khoảng cách → khung đỏ quanh cả hai mặt và thanh cảnh báo; DevTools → Network không có request `/api/identify` khi có 2 mặt; người kia rời đi → tiếp tục.
- Người chưa đăng ký → "Không nhận ra" sau 3 lần gửi có điểm (3 request).
- Che camera 30 giây → "Không nhận diện được, hãy thử lại"; nếu lúc hết giờ có 2 mặt → "Không nhận diện được: có nhiều hơn một khuôn mặt".
- Trang Đăng ký vẫn như cũ (oval, hướng dẫn chặt).

## API

Xem đầy đủ và thử trực tiếp ở `/docs` (Swagger). Lỗi luôn có dạng `{code, message}`.

| Method | Path | Gửi lên | Trả về |
|---|---|---|---|
| POST | `/api/users` | JSON `{"user_id": "user_123", "name": "An"}` (`name` tuỳ chọn, mặc định = `user_id`) | `201 {user_id, name}`; `409 USER_ID_TAKEN`; `422 INVALID_USER_ID` |
| GET | `/api/users` | — | `[{user_id, name, created_at, template_id, enrolled}]` |
| DELETE | `/api/users/{user_id}` | — | `204`; `404 USER_NOT_FOUND` |
| POST | `/api/users/{user_id}/enroll` | multipart, field `images` lặp lại (≤ 8 JPEG) | `{saved, template_id, frames}`; `422 {code, message, frames}` |
| POST | `/api/identify` | multipart `images` | `{attempt_id, status:"scored", matched_user_id, matched_name, top5:[{user_id, name, score}], threshold, frames}` hoặc `{status:"rejected", code, message, main_reason, frames}` |
| GET/PATCH | `/api/attempts`, `/api/attempts/{id}` | PATCH `{"true_user_id": "user_123" \| null}`, `{"labeled": false}`, `{"excluded": true}` | dùng cho trang Thống kê |
| GET | `/api/stats?target_far=0.01&threshold=0.4` | — | FAR, FRR, EER, FTA… |

`user_id` do hệ thống gọi tới cấp (ví dụ id user bên họ): 1–64 ký tự gồm chữ, số, `.` `_` `@` `-`, bắt đầu bằng chữ hoặc số; gửi số nguyên cũng được (lưu thành chuỗi). Tên không cần duy nhất.

DB tạo bởi bản cũ (bảng `persons`, id số) được tự chuyển khi khởi động: `user_id` = id cũ dạng chuỗi (`"4"`), giữ nguyên template và log.

## Quy trình đánh giá gợi ý

1. Ở trang **Đăng ký**, thêm user (`user_id` + tên) rồi đăng ký mỗi người một lần, đủ sáng, nhìn thẳng.
2. Ở trang **Nhận diện**, bấm "Bắt đầu nhận diện" và chạy **ít nhất 10 phiên mỗi người**, đổi điều kiện mỗi lần: ánh sáng, xa/gần, đeo kính, thời điểm khác nhau. Không cần chọn trước ai đang test.
3. Dùng **ít nhất 3 người lạ** (không đăng ký). Đây là nguồn điểm impostor chính để đo FAR.
4. Ở trang **Thống kê**, bật "Chỉ hiện lần quét chưa gắn nhãn" và gắn nhãn từng lần: chọn đúng người, hoặc "Người lạ". Lần chưa gắn nhãn không tính vào thống kê. Nên gắn nhãn ngay sau mỗi buổi test, khi còn nhớ ai đã ngồi trước camera.
5. Ở trang **Thống kê**:
   - Xem histogram genuine và impostor tách nhau đến đâu.
   - Đọc EER và ngưỡng tại FAR mục tiêu.
   - Sửa nhãn sai, loại các lần quét hỏng.
6. Chú ý cảnh báo cỡ mẫu. Với N điểm impostor, không đo được FAR thấp hơn khoảng 1/N.
7. Thống kê tính theo **từng lần gửi ảnh**. Một phiên thử lại tối đa 3 lần có điểm, nên người lạ có tới 3 cơ hội vượt ngưỡng: tỉ lệ nhận nhầm theo phiên cao hơn FAR theo lần gửi hiển thị ở đây.

Lưu ý:
- Đăng ký lại một người sẽ thay template của họ. Các lần quét dùng template cũ được đánh dấu "template cũ" và bị loại khỏi thống kê.
- Xoá một người thì mọi lần quét của người đó bị loại khỏi thống kê.

## Cấu trúc

```
app/            FastAPI (api.py), SQLite (db.py), matcher, metrics, config
app/pipeline/   detector SCRFD, căn chỉnh + tiền xử lý, embedder AdaFace, cổng chất lượng, FacePipeline
static/         các trang HTML/JS (không cần build); js/guidance.js chứa logic hướng dẫn
scripts/        tải model và thư viện frontend, export ONNX
tests/          pytest;  tests_js/  node --test
```

Dự án **không** dùng gói pip `insightface`, vì bản 2.x kéo theo `onnxruntime` bản CPU, xung đột với `onnxruntime-gpu`.
Phần giải mã SCRFD và căn chỉnh 5 điểm (theo template ArcFace) được viết riêng trong `app/pipeline/`.

## Giấy phép

- Weights AdaFace (`minchul/cvlface_adaface_ir101_webface12m`) huấn luyện trên WebFace12M, **chỉ dùng cho nghiên cứu**. Kiểm tra giấy phép trước khi dùng thương mại.
- `det_10g.onnx` (insightface buffalo_l) cũng chỉ cho phép dùng nghiên cứu, phi thương mại.
- MediaPipe (Apache-2.0) và Chart.js (MIT).
