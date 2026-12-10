# Demo đánh giá độ chính xác nhận diện khuôn mặt — Thiết kế

Ngày: 2026-12-10

## 1. Mục đích

Người dùng (một kỹ sư) muốn **tự đánh giá độ chính xác** của pipeline nhận diện khuôn mặt
**AdaFace IR-101 (WebFace12M)** trên **khuôn mặt thật, camera thật** trước khi quyết định xây
bản production. Demo chạy trên trình duyệt: MediaPipe hướng dẫn người dùng đặt mặt đúng chuẩn,
khi ổn định thì gửi 5 frame cách nhau về server để tính và lưu embedding. Mọi lần nhận diện được
ghi lại kèm "đáp án đúng", và có trang thống kê để ra con số FAR/FRR theo ngưỡng.

Câu hỏi demo phải trả lời được: *"Với người và camera của tôi, model này nhầm bao nhiêu, bỏ sót
bao nhiêu, và ngưỡng nên đặt ở đâu?"*

## 2. Mục tiêu / Không làm / Thất bại nếu

**Mục tiêu**
- Trang **Đăng ký**: tạo người (tên), quét mặt chính diện với hướng dẫn real-time, gửi 5 frame,
  server lưu embedding.
- Trang **Nhận diện**: chọn trước "người đang test" (một người đã đăng ký, hoặc "Người lạ"),
  quét, xem top-5 kèm điểm cosine, norm (chất lượng) và kết luận theo ngưỡng (thanh trượt).
  Mỗi lần quét được ghi log kèm nhãn đúng.
- Trang **Thống kê**: phân bố điểm genuine/impostor, bảng và biểu đồ FAR/FRR theo ngưỡng,
  EER, ngưỡng gợi ý tại FAR mục tiêu, rank-1 accuracy, danh sách log (xem ảnh, sửa nhãn, xoá).
- Server tự kiểm tra lại mọi frame (không tin FE).

**Không làm (non-goals)**
- Liveness / chống giả mạo (MiniFASNet) — không liên quan đến đo độ chính xác nhận diện.
- Đăng ký nhiều góc (trái/phải) — chỉ chính diện.
- Benchmark theo thư mục ảnh, so sánh nhiều model (phương án C) — có thể thêm sau, kiến trúc
  phải cho phép thêm (pipeline tách khỏi API).
- Xác thực người dùng, HTTPS, đa người dùng, triển khai production, pgvector/Milvus.
- Hỗ trợ máy yếu / các mức dự phòng.

**Thất bại nếu (anti-goals)**
- Con số thống kê sai do tiền xử lý sai (sai thứ tự kênh màu, không căn chỉnh, quên L2-normalize)
  — demo "chạy" nhưng đo sai thì vô giá trị. Phải có test bảo vệ các điểm này.
- Thống kê trộn lẫn dữ liệu của các phiên bản model/tiền xử lý khác nhau.

## 3. Ràng buộc & môi trường

- Máy chạy: WSL2 Linux, Python 3.10.12, `uv`, Node có sẵn, 20 luồng CPU, 15 GB RAM,
  **RTX 5080 16 GB** (Blackwell — onnxruntime-gpu cần CUDA ≥ 12.8; nếu không chạy được GPU thì
  tự dùng CPU, demo vẫn đủ nhanh).
- Truy cập qua `http://localhost:8000` (camera trình duyệt chỉ cho phép trên localhost/HTTPS).
- License: weights AdaFace (WebFace12M) và InsightFace (SCRFD) chỉ dùng nghiên cứu — chấp nhận
  cho demo nội bộ.
- Thư mục dự án: `/home/tyan/huggingface/face-recognition` (trống, không phải git repo).

## 4. Phương án đã cân nhắc

| | Mô tả | Đánh đổi |
|---|---|---|
| A | Chỉ demo trực tiếp, xem điểm bằng mắt | Nhanh, nhưng không có con số tổng hợp |
| **B (đã chọn)** | A + ghi log mọi lần nhận diện kèm nhãn đúng + trang thống kê FAR/FRR | Ra con số thật trên dữ liệu thật; thêm SQLite + trang biểu đồ |
| C | B + benchmark thư mục ảnh + so sánh AdaFace vs ArcFace | Đánh giá quy mô lớn, gần gấp đôi khối lượng, cần sẵn dataset |

Người dùng chọn **B**. C để sau.

## 5. Kiến trúc

```
Trình duyệt (HTML/JS thuần, không build step)
  MediaPipe Face Landmarker (tasks-vision, self-host trong static/vendor)
  → oval + hướng dẫn + giữ ổn định ~1s → gom frame ~1.5s → chọn 5 frame cách nhau
  → POST multipart 5 JPEG
        │
        ▼
FastAPI (Python, uv)
  pipeline/ (thuần, không phụ thuộc web):
     detector.py   SCRFD-10G (det_10g.onnx của buffalo_l, qua thư viện insightface)
     align.py      insightface.utils.face_align.norm_crop → 112×112
     embedder.py   AdaFace IR-101 ONNX (onnxruntime, CUDA → CPU fallback)
     quality.py    kiểm tra từng frame, xếp hạng theo norm
     matcher.py    cosine với các template trong bộ nhớ
     metrics.py    FAR/FRR/EER/rank-1 từ log
  storage: SQLite (data/app.db) + ảnh trên đĩa (data/images/)
```

## 6. Pipeline xử lý ảnh (quyết định chính, phải đúng)

Đã kiểm tra trực tiếp từ repo `minchul/cvlface_adaface_ir101_webface12m`:
- Input model: `[B,3,112,112]` float32, **RGB**, chuẩn hoá `(x/255 − 0.5)/0.5`. Model **tự** đảo
  RGB→BGR bên trong (`IR_101` dùng `flip=True`) → **không** tự đảo thêm.
- Output: `[B,512]`, **chưa L2-normalize**. Norm = chỉ số chất lượng (AdaFace).

Với mỗi frame nhận được:
1. Decode JPEG (BGR, OpenCV).
2. SCRFD detect. Từ chối nếu số mặt ≠ 1 (mặt có det_score ≥ 0.5 tính là một mặt), det_score < 0.6,
   hoặc bbox rộng < 80 px. Mã lỗi: `NO_FACE`, `MULTIPLE_FACES`, `FACE_TOO_SMALL`.
3. `norm_crop(img_bgr, kps, 112)` → BGR→RGB → chuẩn hoá → CHW.
4. AdaFace → embedding thô; `norm = ||e||`; `e_n = e / norm`.
5. Từ chối nếu `norm < min_norm` (config, mặc định đặt thấp, ví dụ 15 — *giá trị khởi điểm,
   cần chỉnh khi có dữ liệu*; ghi log norm để chỉnh). Mã lỗi `LOW_QUALITY`.

Gộp nhiều frame thành một vector (dùng cho cả đăng ký lẫn truy vấn):
- Lấy tối đa 3 frame hợp lệ có norm cao nhất; **cần ít nhất 2 frame hợp lệ**, nếu không trả lỗi
  `NOT_ENOUGH_GOOD_FRAMES` để FE yêu cầu quét lại.
- Vector = trung bình các `e_n` rồi L2-normalize lại.

Mọi embedding lưu kèm `model_version` (vd `adaface_ir101_wf12m@onnx-v1`); thống kê chỉ dùng
dữ liệu cùng `model_version` hiện tại.

Export ONNX: script `scripts/export_adaface.py` tải repo HF (cần `torch`, `transformers`,
`omegaconf`, `huggingface_hub` — nhóm dependency riêng `export`, không cần lúc chạy server),
export opset 17, batch động, và **kiểm tra sai khác PyTorch↔ONNX < 1e-4**. File đặt tại
`models/adaface_ir101_wf12m.onnx`. SCRFD lấy từ gói `buffalo_l` do insightface tự tải.

## 7. Dữ liệu (SQLite)

- `persons(id, name UNIQUE, created_at)`
- `templates(id, person_id, model_version, embedding BLOB(512 float32), n_frames, created_at)`
  — một template / người / model_version. **Đăng ký lại = thay thế** template cũ.
- `enroll_frames(id, person_id, path, accepted, reject_reason, norm, det_score, created_at)`
- `attempts(id, created_at, model_version, true_person_id NULL = người lạ,
  status 'scored'|'rejected', reject_reason NULL, query_embedding BLOB NULL, query_norm NULL,
  top1_person_id NULL, top1_score NULL,
  scores_json NULL /* [{person_id, template_id, score}] với MỌI template hiện có lúc quét */,
  threshold_at_time, image_path /* frame tốt nhất, hoặc frame đầu nếu bị từ chối */, excluded BOOL)`

*Quyết định của builder (đã ghi rõ):*
- **Lần quét bị server từ chối cũng được ghi** (`status='rejected'`, kèm `reject_reason`). Thống kê
  hiện riêng **tỷ lệ không lấy được mẫu (FTA)** và **FRR "toàn trình" = FRR × (1−FTA) + FTA** cho
  người đã đăng ký, bên cạnh FRR thuần của model — để không che mất các lần cổng chất lượng chặn.
- **Đăng ký lại / template cũ**: mỗi điểm trong `scores_json` gắn `template_id`. Khi thống kê, chỉ
  dùng điểm có `template_id` là template **hiện hành** của người đó; điểm với template cũ bị bỏ.
  Attempt mà điểm genuine dựa trên template cũ → không vào thống kê genuine (trang log hiện nhãn
  "template cũ"). Nhờ vậy quy trình "đăng ký → test → đăng ký lại → test" không bị trộn số liệu.
- **Nhãn hợp lệ**: dropdown "Người đang test" chỉ gồm người **đã có template** + "Người lạ". PATCH
  sửa nhãn chỉ cho phép "Người lạ" hoặc người có điểm trong `scores_json` của attempt đó.

Xoá một người → xoá template của họ; các attempt có `true_person_id` là người đó bị đánh
`excluded` (giữ ảnh để xem lại, không vào thống kê).

## 8. API

| Method | Path | Mô tả |
|---|---|---|
| GET | `/api/health` | model_version, provider (CUDA/CPU) |
| GET | `/api/persons` | danh sách người + đã có template chưa |
| POST | `/api/persons` | `{name}` → tạo người |
| DELETE | `/api/persons/{id}` | xoá người, template, ảnh đăng ký |
| POST | `/api/persons/{id}/enroll` | multipart `images[]` (5 JPEG) → kết quả từng frame + đã lưu chưa |
| POST | `/api/identify` | multipart `images[]` + `true_person_id` (rỗng = người lạ) → top-5, điểm, norm, kết luận theo ngưỡng hiện tại; ghi attempt |
| GET | `/api/attempts` | danh sách log |
| PATCH | `/api/attempts/{id}` | sửa `true_person_id` / `excluded` |
| GET | `/api/stats?target_far=0.01` | số liệu thống kê (mục 9) |
| GET | `/api/images/{path}` | ảnh đã lưu (chỉ trong data/images) |

Phản hồi lỗi chuẩn hoá `{code, message}` với message tiếng Việt hiển thị được cho người dùng.

## 9. Thống kê

Từ các attempt không `excluded`, cùng `model_version`, với scores tại thời điểm quét:
- **Genuine**: attempt có `true_person_id` đã đăng ký → điểm với chính người đó.
- **Impostor**: mọi điểm với người *khác* `true_person_id` (với người lạ: điểm với tất cả).
- **FAR(t)** = tỷ lệ impostor ≥ t; **FRR(t)** = tỷ lệ genuine < t; quét t từ −0.2 đến 1.0 bước 0.01.
- **FTA** = số attempt bị từ chối / tổng attempt (tách theo `reject_reason`); FRR toàn trình như mục 7.
- **EER**, **ngưỡng tại FAR mục tiêu** (mặc định 1%, chọn được 0.1%/1%/5%).
- **Nhận diện 1:N tại ngưỡng t**: rank-1 accuracy (top-1 đúng người và ≥ t), tỷ lệ nhận nhầm
  (top-1 sai người và ≥ t), tỷ lệ người lạ bị nhận nhầm.
- Biểu đồ: histogram genuine vs impostor (chồng lên nhau), đường FAR/FRR theo ngưỡng.
- Hiện **cảnh báo cỡ mẫu**: số genuine, số impostor; ghi rõ FAR thấp hơn ~1/số impostor là không
  đo được.

## 10. Frontend

HTML/JS thuần, 3 trang (`enroll.html`, `identify.html`, `stats.html`) + module JS dùng chung
`capture.js`. Thư viện tự host trong `static/vendor/` (script `scripts/fetch_vendor.sh`):
`@mediapipe/tasks-vision` (WASM + `face_landmarker.task`) và Chart.js.

`capture.js` (dùng chung cho đăng ký và nhận diện):
- Camera 640×480, video hiển thị **dạng gương**; hướng dẫn trái/phải tính theo hình người dùng thấy.
- Face Landmarker chế độ VIDEO, `numFaces: 2`, GPU → CPU fallback, xử lý ~15 fps.
- Kiểm tra theo thứ tự ưu tiên, mỗi lúc một thông báo: không có mặt → nhiều mặt → lệch khỏi tâm
  oval → xa → gần → góc đầu (|yaw|,|pitch| ≤ 15°, |roll| ≤ 10°) → tối/chói → mờ.
- Debounce thông báo ~400 ms. Oval đỏ/xanh, vòng tiến độ.
- Đạt liên tục 1.0 s → gom frame trong 1.5 s (mỗi frame ghi điểm sơ bộ = độ nét × độ chính diện)
  → chọn 5 frame điểm cao nhất, cách nhau ≥ 4 frame được xử lý → nén JPEG (chất lượng 0.9,
  khung hình gốc 640×480, không cắt) → gửi. Mất trạng thái OK giữa chừng → reset.
- Khi chờ server: hiện "Đang xử lý…"; nếu lỗi → hiện message và cho quét lại.

Trang Nhận diện: dropdown "Người đang test" (bắt buộc chọn, gồm "Người lạ"), thanh trượt ngưỡng
(mặc định từ config, chỉ đổi cách hiển thị kết luận, không đổi dữ liệu đã lưu), bảng top-5 kèm
điểm, norm của query, kết luận ĐÚNG/SAI so với nhãn.

Trang Thống kê: các số liệu mục 9, biểu đồ, bảng log có ảnh thu nhỏ, sửa nhãn, loại khỏi thống kê.

## 11. Cấu hình

`config.toml` (hoặc biến môi trường): `threshold` (mặc định 0.4 — *khởi điểm*), `min_norm`,
`det_score_min`, `min_face_px`, `providers`, `data_dir`, `model_path`, `model_version`.

## 12. Kiểm thử

- Unit (pytest): `metrics` (FAR/FRR/EER với dữ liệu tổng hợp biết trước đáp án), gộp top-3 /
  chuẩn hoá, matcher, chọn lỗi khi không đủ frame.
- Test tiền xử lý: một ảnh mẫu đi qua pipeline cho tensor đúng shape, đúng dải giá trị, đúng RGB;
  hai ảnh lật ngang của cùng một khuôn mặt cho cosine cao hơn hẳn so với ảnh mặt khác
  (dùng ảnh mẫu có sẵn của insightface, ví dụ `t1.jpg`, nếu có).
- API test với TestClient (DB tạm).
- Frontend: kiểm thử tay theo checklist (các thông báo hướng dẫn, gửi 5 frame, lỗi server).

## 13. Để builder tự quyết

Bố cục và style giao diện, cấu trúc file chi tiết, cách hiển thị biểu đồ, cách đóng gói
(uv + `uvicorn`, Docker là tuỳ chọn), tên mã lỗi bổ sung.
