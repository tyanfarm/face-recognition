# Demo đánh giá độ chính xác nhận diện khuôn mặt — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Demo trên trình duyệt: MediaPipe hướng dẫn đặt mặt → gửi 5 frame → server (SCRFD + AdaFace IR-101 ONNX) lưu template; trang nhận diện ghi log mọi lần quét kèm nhãn đúng; trang thống kê FAR/FRR/EER/FTA.

**Architecture:** FastAPI phục vụ cả API lẫn trang tĩnh (HTML/JS thuần, không build step). Pipeline ảnh (`app/pipeline/`) thuần Python, không phụ thuộc web, để sau này tái dùng cho benchmark thư mục ảnh. Logic hướng dẫn FE nằm trong một module JS thuần (`guidance.js`) test được bằng `node --test`. Dữ liệu ở SQLite + ảnh trên đĩa.

**Tech Stack:** Python 3.10, uv, FastAPI, uvicorn, python-multipart, numpy, opencv-python-headless, onnxruntime-gpu 1.23.x (CUDA→CPU fallback), tomli, pytest; `@mediapipe/tasks-vision@1.3.0`, `chart.js@4.6.3` (tự host); nhóm `export`: torch, transformers, omegaconf, huggingface_hub, onnx.

**Spec:** `docs/superpowers/specs/2026-12-10-face-recognition-eval-design.md`

## Global Constraints

- Thư mục gốc: `/home/tyan/huggingface/face-recognition`; mọi lệnh chạy từ đây. Chạy server: `uv run uvicorn app.main:app --port 8000`, mở `http://localhost:8000`.
- **Không** dùng gói pip `insightface` (bản 2.x đổi cấu trúc và kéo `onnxruntime` CPU gây xung đột với `onnxruntime-gpu`). SCRFD giải mã tự viết; `det_10g.onnx` lấy từ `https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip`.
- AdaFace input: `[B,3,112,112]` float32, **RGB**, `(x/255 − 0.5)/0.5`; model tự đảo kênh bên trong — **không** đảo thêm. Output `[B,512]` **chưa** L2-normalize; `norm = ||e||`.
- Căn chỉnh: similarity transform 5 điểm về template ArcFace 112×112:
  `[[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]]`.
- Giá trị config mặc định (`config.toml`): `threshold=0.4`, `min_norm=15.0`, `det_score_min=0.6`, `det_count_thresh=0.5`, `min_face_px=80`, `top_k_frames=3`, `min_good_frames=2`, `max_images=8`, `det_size=640`, `providers=["CUDAExecutionProvider","CPUExecutionProvider"]`, `data_dir="data"`, `model_path="models/adaface_ir101_wf12m.onnx"`, `det_model_path="models/det_10g.onnx"`, `model_version="adaface_ir101_wf12m@onnx-v1"`.
- Mã lỗi & thông điệp (tiếng Việt, hiển thị cho người dùng) — đặt trong `app/pipeline/types.py`:
  `INVALID_IMAGE`="Ảnh không hợp lệ", `NO_FACE`="Không thấy rõ khuôn mặt", `MULTIPLE_FACES`="Chỉ để một người trong khung", `FACE_TOO_SMALL`="Khuôn mặt quá nhỏ, hãy lại gần hơn", `LOW_QUALITY`="Ảnh chất lượng thấp (mờ/tối/nghiêng)", `NOT_ENOUGH_GOOD_FRAMES`="Không đủ ảnh tốt, vui lòng quét lại", `PERSON_NOT_FOUND`="Không tìm thấy người này", `INVALID_LABEL`="Nhãn không hợp lệ", `NAME_TAKEN`="Tên đã tồn tại", `INVALID_NAME`="Tên không hợp lệ", `TOO_MANY_IMAGES`="Quá nhiều ảnh".
- Lỗi API trả `{"code","message"}` (enroll thất bại kèm thêm `"frames"`).
- `data/`, `models/`, `static/vendor/`, `tests/assets/` nằm trong `.gitignore`.
- Mọi embedding/attempt lưu kèm `model_version`; thống kê chỉ dùng `model_version` hiện tại và chỉ điểm so với template **hiện hành**.

## Review Focus

1. **Trùng tên người (kể cả khác khoảng trắng đầu/cuối) / tên rỗng hoặc toàn khoảng trắng** → 409 `NAME_TAKEN` / 422 `INVALID_NAME`, không tạo bản ghi. Test ở Task 6.
2. **Upload file không phải ảnh hoặc JPEG hỏng lẫn trong 5 frame** → frame đó bị `INVALID_IMAGE`, các frame còn lại vẫn xử lý; không 500. Test ở Task 3.
3. **Ảnh có mặt người phụ mờ phía sau (det_score 0.5–0.6)** → vẫn tính là nhiều mặt (`MULTIPLE_FACES`) chứ không âm thầm chọn một mặt. Test ở Task 3.
4. **Thống kê khi chưa có dữ liệu / chỉ có impostor / chỉ có genuine** → trả số liệu rỗng hoặc `null` cho EER, không chia cho 0, trang thống kê hiển thị "chưa đủ dữ liệu". Test ở Task 4.
5. **Đường dẫn ảnh kiểu `../../etc/passwd` ở `/api/images/`** → 404. Test ở Task 6.

---

## File Structure

```
face-recognition/
  pyproject.toml, config.toml, .gitignore, README.md
  app/
    __init__.py
    config.py            Settings + load_settings()
    main.py              app = create_app(load_settings())
    api.py               create_app(settings, pipeline=None, repo=None) — routes
    db.py                Repo (sqlite3)
    matcher.py           score_all()
    metrics.py           compute_stats()  (thuần, không I/O)
    pipeline/
      __init__.py
      types.py           RejectCode, MESSAGES, FrameResult, AggregateResult, ProcessResult
      preprocess.py      align_face(), to_model_input()
      detector.py        ScrfdDetector
      embedder.py        AdaFaceEmbedder
      quality.py         check_detections(), aggregate()
      service.py         FacePipeline (ghép các bước)
  scripts/
    fetch_models.sh      tải det_10g.onnx + ảnh test t1.jpg
    export_adaface.py    export AdaFace → ONNX + kiểm tra parity
    fetch_vendor.sh      tải tasks-vision + face_landmarker.task + chart.js
  static/
    index.html, enroll.html, identify.html, stats.html, css/style.css
    js/guidance.js       logic thuần (test bằng node)
    js/capture.js        camera + MediaPipe + vẽ oval + gom frame
    js/api.js            fetch helpers
    js/enroll.js, js/identify.js, js/stats.js
  tests/                 pytest
  tests_js/guidance.test.mjs
```

---

### Task 1: Khởi tạo project + cấu hình

**Files:**
- Create: `pyproject.toml`, `config.toml`, `.gitignore`, `app/__init__.py`, `app/config.py`, `app/pipeline/__init__.py`, `tests/__init__.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) class Settings` với đúng các field & mặc định ở Global Constraints (`det_size: int`, `providers: list[str]` dùng `field(default_factory=...)`), cộng `root: Path` (thư mục project). `load_settings(path: Path | None = None) -> Settings`: đọc TOML (bằng `tomli`), key thiếu dùng mặc định, key lạ → `ValueError`; mặc định đọc `<root>/config.toml`. Đường dẫn tương đối (`data_dir`, `model_path`, `det_model_path`) được resolve theo `root`.

- [ ] **Step 1: `git init`, tạo `.gitignore`** (`data/`, `models/`, `static/vendor/`, `tests/assets/`, `.venv/`, `__pycache__/`, `*.db`).

- [ ] **Step 2: Tạo `pyproject.toml`** — project `face-recognition`, `requires-python = ">=3.10,<3.11"`, dependencies: `fastapi`, `uvicorn[standard]`, `python-multipart`, `numpy<2.3`, `opencv-python-headless`, `onnxruntime-gpu==1.23.*`, `tomli`; `[dependency-groups] dev = ["pytest", "httpx"]`, `export = ["torch", "transformers==4.44.*", "omegaconf", "huggingface_hub", "onnx", "pyyaml"]`. Chạy `uv sync --group dev`. Expected: cài thành công.

- [ ] **Step 3: Viết test thất bại `tests/test_config.py`**

```python
def test_defaults_when_file_missing(tmp_path):
    s = load_settings(tmp_path / "nope.toml")
    assert s.threshold == 0.4 and s.min_norm == 15.0 and s.top_k_frames == 3
    assert s.providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert s.model_version == "adaface_ir101_wf12m@onnx-v1"

def test_override_and_relative_paths(tmp_path):
    p = tmp_path / "c.toml"; p.write_text('threshold = 0.35\ndata_dir = "d"\n')
    s = load_settings(p)
    assert s.threshold == 0.35 and s.data_dir == s.root / "d"

def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "c.toml"; p.write_text("thresold = 0.3\n")
    with pytest.raises(ValueError): load_settings(p)
```
(`root` của settings = thư mục chứa file config.)

- [ ] **Step 4:** `uv run pytest tests/test_config.py -v` → FAIL (import error).
- [ ] **Step 5: Implement `app/config.py`**, tạo `config.toml` ghi đủ các giá trị mặc định (có comment "giá trị khởi điểm, chỉnh khi có dữ liệu" cạnh `threshold` và `min_norm`).
- [ ] **Step 6:** `uv run pytest tests/test_config.py -v` → PASS.
- [ ] **Step 7: Commit** `git add -A && git commit -m "chore: scaffold project and settings"`

---

### Task 2: Model — tải SCRFD, export AdaFace, tiền xử lý + embedder

**Files:**
- Create: `scripts/fetch_models.sh`, `scripts/export_adaface.py`, `app/pipeline/types.py`, `app/pipeline/preprocess.py`, `app/pipeline/embedder.py`, `tests/conftest.py`, `tests/test_preprocess.py`, `tests/test_embedder.py`

**Interfaces:**
- Produces (`types.py`): `class RejectCode(str, Enum)` với mọi mã ở Global Constraints; `MESSAGES: dict[RejectCode, str]`.
- Produces (`preprocess.py`):
  - `ARCFACE_TEMPLATE: np.ndarray` (5×2 float32, giá trị ở Global Constraints)
  - `align_face(img_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray` → ảnh BGR uint8 112×112. Dùng `cv2.estimateAffinePartial2D(kps, ARCFACE_TEMPLATE, method=cv2.LMEDS)` + `cv2.warpAffine(..., (112,112), borderValue=0)`.
  - `to_model_input(aligned_bgr: np.ndarray) -> np.ndarray` → float32 `[3,112,112]`, RGB, `(x/255-0.5)/0.5`.
- Produces (`embedder.py`): `class AdaFaceEmbedder(model_path: Path, providers: list[str])` với `embed(batch: np.ndarray[N,3,112,112]) -> np.ndarray[N,512]` (thô, chưa normalize), thuộc tính `provider: str` (provider thực sự đang dùng, `session.get_providers()[0]`). Khi khởi tạo với CUDA lỗi → log cảnh báo, tạo lại session chỉ CPU.
- Produces (`tests/conftest.py`): fixture `assets_dir` (= `tests/assets`), marker `models` — test gắn marker này `pytest.skip` nếu thiếu file model.

- [ ] **Step 1: `scripts/fetch_models.sh`** — tạo `models/`, `tests/assets/`; tải `buffalo_l.zip` vào thư mục tạm, giải nén **chỉ** `det_10g.onnx` vào `models/`; tải `https://raw.githubusercontent.com/deepinsight/insightface/master/python-package/insightface/data/images/t1.jpg` vào `tests/assets/t1.jpg`. Idempotent (bỏ qua nếu đã có). Chạy: `bash scripts/fetch_models.sh` → `ls models/det_10g.onnx tests/assets/t1.jpg` có cả hai.

- [ ] **Step 2: `scripts/export_adaface.py`** — `snapshot_download("minchul/cvlface_adaface_ir101_webface12m", local_dir="models/hf_adaface_ir101_wf12m")`; load bằng `AutoModel.from_pretrained(path, trust_remote_code=True)` với `os.chdir(path)` + `sys.path.insert(0, path)` như README của repo (khôi phục cwd sau đó); `.eval()`; `torch.onnx.export` opset 17, `input_names=["input"]`, `output_names=["embedding"]`, trục 0 động → `models/adaface_ir101_wf12m.onnx`; kiểm tra với `x = torch.randn(4,3,112,112)`: `max|torch − onnxruntime(CPU)| < 1e-4`, in ra và `sys.exit(1)` nếu vượt. Nếu output PyTorch là tuple, lấy phần tử 0. Chạy: `uv run --group export python scripts/export_adaface.py` → in `max diff` < 1e-4, file onnx ~260 MB.

- [ ] **Step 3: Viết test thất bại `tests/test_preprocess.py`**

```python
def test_to_model_input_shape_range_and_rgb():
    img = np.zeros((112, 112, 3), np.uint8); img[..., 2] = 255   # BGR: kênh đỏ
    x = to_model_input(img)
    assert x.shape == (3, 112, 112) and x.dtype == np.float32
    assert np.allclose(x[0], 1.0) and np.allclose(x[1], -1.0) and np.allclose(x[2], -1.0)  # R ở kênh 0

def test_align_maps_keypoints_onto_template():
    xs, ys = np.meshgrid(np.arange(640), np.arange(480))
    img = np.dstack([xs * 255 // 639, ys * 255 // 479, (xs + ys) * 255 // 1118]).astype(np.uint8)  # gradient mượt, không wrap
    kps = ARCFACE_TEMPLATE * 2.0 + np.array([200, 100], np.float32)   # mặt phóng to 2×, dịch
    out = align_face(img, kps)
    assert out.shape == (112, 112, 3)
    expected = cv2.resize(img[100:324, 200:424], (112, 112), interpolation=cv2.INTER_AREA)
    assert np.abs(out.astype(int) - expected.astype(int)).mean() < 3   # cùng vùng ảnh
```

- [ ] **Step 4:** `uv run pytest tests/test_preprocess.py -v` → FAIL.
- [ ] **Step 5: Implement `types.py`, `preprocess.py`.**
- [ ] **Step 6:** `uv run pytest tests/test_preprocess.py -v` → PASS.

- [ ] **Step 7: Viết test `tests/test_embedder.py`** (marker `models`)

```python
def test_embed_shape_and_unnormalized(settings):
    e = AdaFaceEmbedder(settings.model_path, ["CPUExecutionProvider"])
    out = e.embed(np.random.randn(2, 3, 112, 112).astype(np.float32))
    assert out.shape == (2, 512) and out.dtype == np.float32
    assert not np.allclose(np.linalg.norm(out, axis=1), 1.0)

def test_provider_reported(settings):
    e = AdaFaceEmbedder(settings.model_path, settings.providers)
    assert e.provider in ("CUDAExecutionProvider", "CPUExecutionProvider")
```

- [ ] **Step 8: Implement `embedder.py`**; `uv run pytest tests/test_embedder.py -v` → PASS (không skip; nếu skip nghĩa là Step 2 chưa chạy). Ghi lại provider thực tế trong output.
- [ ] **Step 9: Commit** `git add -A && git commit -m "feat: model scripts, preprocessing and AdaFace embedder"`

---

### Task 3: Detector SCRFD + kiểm tra chất lượng + gộp frame + FacePipeline

**Files:**
- Create: `app/pipeline/detector.py`, `app/pipeline/quality.py`, `app/pipeline/service.py`, `tests/test_detector.py`, `tests/test_quality.py`, `tests/test_service.py`

**Interfaces:**
- Consumes: Task 2 (`align_face`, `to_model_input`, `AdaFaceEmbedder`, `RejectCode`, `MESSAGES`), `Settings`.
- Produces (`detector.py`): `@dataclass Detection(bbox: np.ndarray[4] x1y1x2y2, kps: np.ndarray[5,2], score: float)`; `class ScrfdDetector(model_path: Path, providers: list[str], det_size: int = 640)` với `detect(img_bgr, thresh: float) -> list[Detection]` sắp theo score giảm dần.
- Produces (`types.py`, bổ sung):
  - `@dataclass FrameResult(index: int, ok: bool, reason: RejectCode | None, det_score: float | None, norm: float | None, embedding: np.ndarray | None  # đã L2-normalize)`, method `to_public() -> dict` gồm `index, accepted, code, message, det_score, norm` (không có embedding).
  - `@dataclass AggregateResult(ok: bool, reason: RejectCode | None, vector: np.ndarray | None, used_indices: list[int], best_index: int | None, norm: float | None  # norm của frame tốt nhất)`.
  - `@dataclass ProcessResult(frames: list[FrameResult], aggregate: AggregateResult)`.
- Produces (`quality.py`): `check_detections(dets: list[Detection], s: Settings) -> tuple[RejectCode | None, Detection | None]`; `aggregate(frames: list[FrameResult], top_k: int, min_good: int) -> AggregateResult`.
- Produces (`service.py`): `class FacePipeline(settings: Settings)` (tự tạo detector + embedder) với `process(images: list[bytes]) -> ProcessResult` và `info() -> dict` = `{"model_version", "provider"}`. Có hàm khởi tạo thứ hai cho test: `FacePipeline.from_parts(settings, detector, embedder)`.

- [ ] **Step 1: Implement `ScrfdDetector`** — thuật toán SCRFD chuẩn (như `scrfd.py` của insightface): letterbox ảnh vào `det_size×det_size` (resize giữ tỉ lệ, pad góc trên-trái, ghi `scale`), blob `(img − 127.5)/128`, **BGR→RGB** (`swapRB=True` với `cv2.dnn.blobFromImage`), chạy ONNX; với 3 stride `[8,16,32]`, 2 anchor/điểm: output theo thứ tự `scores[0..2], bboxes[3..5], kps[6..8]`; tâm anchor `(x*stride, y*stride)`; bbox = tâm ∓ `distance*stride`; kps = tâm + `offset*stride`; lọc `score ≥ thresh`; chia `scale`; NMS IoU 0.4 (`cv2.dnn.NMSBoxes` hoặc tự viết). Chỉ cần viết test ở Step 2 làm chuẩn.

- [ ] **Step 2: Test `tests/test_detector.py`** (marker `models`)

```python
def test_detects_group_photo(settings, assets_dir):
    det = ScrfdDetector(settings.det_model_path, ["CPUExecutionProvider"])
    faces = det.detect(cv2.imread(str(assets_dir / "t1.jpg")), thresh=0.5)
    assert len(faces) == 6
    for f in faces:
        x1, y1, x2, y2 = f.bbox
        assert x1 < f.kps[:, 0].min() and f.kps[:, 0].max() < x2   # landmark nằm trong bbox
        assert f.kps[0, 0] < f.kps[1, 0]                           # mắt trái-ảnh trước mắt phải-ảnh

def test_blank_image_has_no_face(settings):
    det = ScrfdDetector(settings.det_model_path, ["CPUExecutionProvider"])
    assert det.detect(np.full((480, 640, 3), 127, np.uint8), thresh=0.5) == []
```
Run `uv run pytest tests/test_detector.py -v` → PASS.

- [ ] **Step 3: Viết test thất bại `tests/test_quality.py`** (thuần, không model; helper `D(score, w)` tạo Detection bbox rộng `w`)

```python
def test_no_face():            assert check_detections([], S)[0] == RejectCode.NO_FACE
def test_background_face_counts_as_multiple():
    assert check_detections([D(0.9, 200), D(0.55, 60)], S)[0] == RejectCode.MULTIPLE_FACES
def test_low_score_single_face(): assert check_detections([D(0.55, 200)], S)[0] == RejectCode.NO_FACE
def test_too_small():          assert check_detections([D(0.9, 70)], S)[0] == RejectCode.FACE_TOO_SMALL
def test_ok():                 code, d = check_detections([D(0.9, 200)], S); assert code is None and d is not None

def test_aggregate_takes_top3_by_norm_and_renormalizes():
    frames = [F(i, ok=True, norm=n, emb=unit(i)) for i, n in enumerate([20, 30, 25, 10, 28])]
    r = aggregate(frames, top_k=3, min_good=2)
    assert r.ok and sorted(r.used_indices) == [1, 2, 4] and r.best_index == 1 and r.norm == 30
    assert np.isclose(np.linalg.norm(r.vector), 1.0)
    assert np.allclose(r.vector, normalize(unit(1) + unit(2) + unit(4)))

def test_aggregate_needs_two_good_frames():
    frames = [F(0, ok=True, norm=20, emb=unit(0))] + [F(i, ok=False, reason=RejectCode.NO_FACE) for i in (1, 2, 3, 4)]
    r = aggregate(frames, 3, 2)
    assert not r.ok and r.reason == RejectCode.NOT_ENOUGH_GOOD_FRAMES and r.best_index == 0
```
(`S` = `Settings` mặc định; `unit(i)` = vector one-hot 512 chiều tại vị trí i. Khi thất bại, `best_index` = frame hợp lệ có norm cao nhất, hoặc `0` nếu không có frame hợp lệ — để luôn có ảnh lưu vào log.)

- [ ] **Step 4:** `uv run pytest tests/test_quality.py -v` → FAIL.
- [ ] **Step 5: Implement `quality.py`** — `check_detections`: đếm detection có `score ≥ det_count_thresh` (detector đã được gọi với `thresh=det_count_thresh`); 0 → `NO_FACE`; >1 → `MULTIPLE_FACES`; score < `det_score_min` → `NO_FACE`; bbox rộng < `min_face_px` → `FACE_TOO_SMALL`.
- [ ] **Step 6:** `uv run pytest tests/test_quality.py -v` → PASS.

- [ ] **Step 7: Viết test thất bại `tests/test_service.py`** — dùng `FacePipeline.from_parts` với detector/embedder giả (detector giả trả về detection định trước theo index ảnh; embedder giả trả về vector có norm định trước):

```python
def test_corrupt_image_rejected_others_processed():
    p = make_pipeline(norms=[30, 30, 30, 30, 30])
    r = p.process([b"not a jpeg"] + [jpeg_bytes()] * 4)
    assert r.frames[0].reason == RejectCode.INVALID_IMAGE
    assert all(f.ok for f in r.frames[1:]) and r.aggregate.ok

def test_low_norm_rejected():
    r = make_pipeline(norms=[5, 30, 30, 30, 30]).process([jpeg_bytes()] * 5)
    assert r.frames[0].reason == RejectCode.LOW_QUALITY and r.frames[0].norm == 5

def test_frames_embedded_in_one_batch():
    p = make_pipeline(norms=[30] * 5); p.process([jpeg_bytes()] * 5)
    assert p.embedder.calls == [5]
```

- [ ] **Step 8: Implement `service.py`** — decode bằng `cv2.imdecode` (None → `INVALID_IMAGE`); detect với `thresh=det_count_thresh`; `check_detections`; `align_face` + `to_model_input` cho frame đạt; embed **một batch** cho mọi frame đạt; `norm < min_norm` → `LOW_QUALITY` (vẫn ghi norm); embedding lưu dạng đã L2-normalize; `aggregate(frames, top_k_frames, min_good_frames)`.
- [ ] **Step 9: Test sanity với model thật** (marker `models`) trong `tests/test_service.py`:

```python
def test_real_same_face_scores_higher_than_other(settings, assets_dir):
    p = FacePipeline(settings)
    img = cv2.imread(str(assets_dir / "t1.jpg"))
    faces = p.detector.detect(img, 0.5)
    a, b = crop_with_margin(img, faces[0]), crop_with_margin(img, faces[1])   # mỗi crop 1 mặt, pad 50%
    enc = lambda im: cv2.imencode(".jpg", im)[1].tobytes()
    ra = p.process([enc(a), enc(cv2.flip(a, 1))])
    rb = p.process([enc(b), enc(cv2.flip(b, 1))])
    fa, fa_flip, fb = ra.frames[0].embedding, ra.frames[1].embedding, rb.frames[0].embedding
    assert float(fa @ fa_flip) > 0.6 and float(fa @ fb) < 0.4
```
Đây là test bảo vệ anti-goal "tiền xử lý sai mà vẫn chạy". Nếu fail với min_norm, hạ `min_norm` trong settings của test (ảnh nhóm có mặt nhỏ), không sửa pipeline.

- [ ] **Step 10:** `uv run pytest tests/test_service.py tests/test_quality.py tests/test_detector.py -v` → PASS.
- [ ] **Step 11: Commit** `git commit -am "feat: SCRFD detector, quality gate, aggregation, FacePipeline"` (kèm `git add` file mới).

---

### Task 4: Matcher + Metrics

**Files:**
- Create: `app/matcher.py`, `app/metrics.py`, `tests/test_matcher.py`, `tests/test_metrics.py`

**Interfaces:**
- Produces (`matcher.py`): `@dataclass ScoreEntry(person_id: int, template_id: int, score: float)`; `score_all(query: np.ndarray, templates: dict[int, tuple[int, np.ndarray]]) -> list[ScoreEntry]` (templates: person_id → (template_id, vector đã normalize)), sắp giảm dần; rỗng nếu không có template.
- Produces (`metrics.py`):
  - `@dataclass AttemptForStats(true_person_id: int | None, status: str  # "scored"|"rejected", reject_reason: str | None, scores: list[ScoreEntry])`
  - `compute_stats(attempts: list[AttemptForStats], current_templates: dict[int, int], threshold: float, target_far: float) -> dict` (current_templates: person_id → template_id hiện hành). Trả dict JSON-được với khoá:
    `n_attempts, n_scored, n_rejected, n_genuine, n_impostor, fta, fta_by_reason, fta_genuine, thresholds, far, frr, frr_e2e, eer, eer_threshold, target_far, threshold_at_target, min_measurable_far, hist{bins, genuine, impostor}, ident{threshold, n_known, n_unknown, rank1_accuracy, misident_rate, unknown_false_accept_rate}, stale_attempts`.

Định nghĩa (chép từ spec, chốt chi tiết):
- Chỉ dùng điểm có `template_id == current_templates.get(person_id)`. Attempt có `true_person_id` đã biết mà điểm genuine không thuộc template hiện hành (hoặc người đó không còn template) → đếm vào `stale_attempts`, bỏ khỏi mọi thống kê genuine/ident; điểm impostor của nó cũng bỏ.
- Genuine: điểm với `true_person_id`. Impostor: điểm hợp lệ với mọi người khác (người lạ: với tất cả).
- `thresholds = round(arange(-0.2, 1.0+1e-9, 0.01), 2)`; `far[i] = mean(imp ≥ t)`, `frr[i] = mean(gen < t)`; danh sách rỗng → `None` ở từng phần tử.
- `fta = n_rejected / n_attempts`; `fta_by_reason` đếm theo mã; `fta_genuine` = tỷ lệ bị từ chối trong các attempt có `true_person_id` ≠ None (không tính stale — với attempt bị từ chối, coi là không stale nếu người đó còn template hiện hành); `frr_e2e[i] = frr[i]*(1−fta_genuine) + fta_genuine`.
- EER: index `argmin |far−frr|`; `eer = (far+frr)/2` tại đó; cần cả genuine lẫn impostor, nếu không → `eer = eer_threshold = None`.
- `threshold_at_target` = ngưỡng nhỏ nhất có `far ≤ target_far`; `None` nếu không có impostor. `min_measurable_far = 1/n_impostor` (hoặc `None`).
- `hist.bins`: cạnh từ −0.2 đến 1.0 bước 0.02 (61 cạnh, 60 ô); `genuine`/`impostor` là số đếm mỗi ô (`np.histogram`).
- Ident tại `threshold`: top-1 = điểm cao nhất trong các điểm hợp lệ. Người đã biết: đúng nếu top-1 là chính họ và ≥ t; nhầm nếu top-1 là người khác và ≥ t. Người lạ: nhận nhầm nếu top-1 ≥ t. Tỷ lệ chia trên số attempt **scored** tương ứng; mẫu số 0 → `None`.

- [ ] **Step 1: Viết test thất bại**

```python
def test_score_all_sorted():
    t = {1: (10, unit(0)), 2: (20, normalize(unit(0) + unit(1)))}
    r = score_all(unit(0), t)
    assert [e.person_id for e in r] == [1, 2] and np.isclose(r[0].score, 1.0)

def A(true, scores, status="scored", reason=None):  # scores: [(pid, tid, score)]
    return AttemptForStats(true, status, reason, [ScoreEntry(*s) for s in scores])

CUR = {1: 10, 2: 20}

def test_far_frr_and_eer_on_known_data():
    atts = [A(1, [(1, 10, 0.8), (2, 20, 0.1)]), A(2, [(1, 10, 0.3), (2, 20, 0.7)]), A(None, [(1, 10, 0.2), (2, 20, 0.5)])]
    s = compute_stats(atts, CUR, threshold=0.4, target_far=0.25)
    assert s["n_genuine"] == 2 and s["n_impostor"] == 4
    i = s["thresholds"].index(0.4)
    assert s["far"][i] == 0.25 and s["frr"][i] == 0.0
    assert s["threshold_at_target"] == 0.31          # nhỏ nhất có FAR ≤ 0.25 (imp: 0.1,0.3,0.2,0.5)
    assert s["ident"]["rank1_accuracy"] == 1.0 and s["ident"]["unknown_false_accept_rate"] == 1.0

def test_stale_template_scores_excluded():
    s = compute_stats([A(1, [(1, 9, 0.9), (2, 20, 0.1)])], CUR, 0.4, 0.01)
    assert s["n_genuine"] == 0 and s["stale_attempts"] == 1

def test_rejected_counts_in_fta_and_e2e():
    atts = [A(1, [(1, 10, 0.8), (2, 20, 0.1)]), A(1, [], status="rejected", reason="NO_FACE")]
    s = compute_stats(atts, CUR, 0.4, 0.01)
    assert s["fta"] == 0.5 and s["fta_genuine"] == 0.5 and s["fta_by_reason"] == {"NO_FACE": 1}
    i = s["thresholds"].index(0.4)
    assert s["frr"][i] == 0.0 and s["frr_e2e"][i] == 0.5

def test_empty_and_one_sided_inputs_do_not_crash():
    for atts in ([], [A(None, [(1, 10, 0.2)])], [A(1, [(1, 10, 0.9)])]):
        s = compute_stats(atts, CUR, 0.4, 0.01)
        assert s["eer"] is None
    json.dumps(compute_stats([], CUR, 0.4, 0.01))   # JSON-được
```

- [ ] **Step 2:** `uv run pytest tests/test_matcher.py tests/test_metrics.py -v` → FAIL.
- [ ] **Step 3: Implement `matcher.py`, `metrics.py`** (numpy; mọi số trả về là `float`/`int`/`None` Python, không phải numpy scalar).
- [ ] **Step 4:** → PASS.
- [ ] **Step 5: Commit** `git commit -m "feat: matcher and FAR/FRR/EER/FTA metrics"`

---

### Task 5: Lưu trữ SQLite

**Files:**
- Create: `app/db.py`, `tests/test_db.py`

**Interfaces:**
- Consumes: `ScoreEntry` (Task 4).
- Produces: `class Repo(db_path: Path)` (sqlite3, `check_same_thread=False`, một `threading.Lock` bao mọi thao tác, `PRAGMA foreign_keys=ON`; tạo bảng khi khởi tạo theo schema spec mục 7). Embedding lưu `np.float32.tobytes()`. Methods:
  - `create_person(name: str) -> int` (tên đã `strip()`; trùng → `sqlite3.IntegrityError`)
  - `list_persons(model_version: str) -> list[dict]` mỗi phần tử `{id, name, template_id | None, created_at}`
  - `get_person(person_id) -> dict | None`
  - `delete_person(person_id) -> list[str]` (xoá template + enroll_frames, đánh `excluded=1` các attempt có `true_person_id` đó; trả danh sách `path` ảnh đăng ký để API xoá file)
  - `save_template(person_id, model_version, vector: np.ndarray, n_frames: int) -> int` (xoá template cũ cùng person+model_version trước — thay thế)
  - `current_templates(model_version) -> dict[int, tuple[int, np.ndarray]]`
  - `add_enroll_frame(person_id, path, accepted: bool, reject_reason: str | None, norm, det_score) -> int`
  - `add_attempt(*, model_version, true_person_id, status, reject_reason, query_embedding, query_norm, top1_person_id, top1_score, scores: list[ScoreEntry], threshold_at_time, image_path) -> int` (`scores` lưu JSON `[{person_id, template_id, score}]`)
  - `list_attempts(model_version) -> list[dict]` (mới nhất trước; `scores` đã parse thành list `ScoreEntry`; có `excluded`)
  - `get_attempt(attempt_id) -> dict | None`
  - `update_attempt(attempt_id, *, true_person_id=UNSET, excluded=UNSET) -> None` (`UNSET` sentinel để phân biệt "không đổi" với "đặt None = người lạ")

- [ ] **Step 1: Viết test thất bại `tests/test_db.py`**

```python
def test_reenroll_replaces_template(repo):
    pid = repo.create_person("An")
    t1 = repo.save_template(pid, "v1", unit(0), 3); t2 = repo.save_template(pid, "v1", unit(1), 3)
    cur = repo.current_templates("v1")
    assert cur[pid][0] == t2 != t1 and np.allclose(cur[pid][1], unit(1))

def test_duplicate_name_rejected(repo):
    repo.create_person("An")
    with pytest.raises(sqlite3.IntegrityError): repo.create_person(" An ")

def test_delete_person_excludes_attempts(repo):
    pid = repo.create_person("An"); repo.save_template(pid, "v1", unit(0), 3)
    aid = repo.add_attempt(model_version="v1", true_person_id=pid, status="scored", reject_reason=None,
                           query_embedding=unit(0), query_norm=30.0, top1_person_id=pid, top1_score=0.9,
                           scores=[ScoreEntry(pid, 1, 0.9)], threshold_at_time=0.4, image_path="x.jpg")
    repo.delete_person(pid)
    assert repo.get_attempt(aid)["excluded"] and repo.current_templates("v1") == {}

def test_update_attempt_label_to_unknown(repo):
    ...  # tạo attempt có true_person_id=pid; update_attempt(aid, true_person_id=None) → get_attempt(...)["true_person_id"] is None
```
(fixture `repo` = `Repo(tmp_path / "t.db")`.)

- [ ] **Step 2:** `uv run pytest tests/test_db.py -v` → FAIL. **Step 3:** implement. **Step 4:** → PASS.
- [ ] **Step 5: Commit** `git commit -m "feat: sqlite repository"`

---

### Task 6: API FastAPI

**Files:**
- Create: `app/api.py`, `app/main.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: `Settings`, `FacePipeline` (`process`, `info`), `ProcessResult`/`FrameResult.to_public()`, `Repo`, `score_all`, `compute_stats`/`AttemptForStats`, `RejectCode`/`MESSAGES`.
- Produces: `create_app(settings: Settings, pipeline=None, repo=None) -> FastAPI` (None → tạo thật: `FacePipeline(settings)`, `Repo(settings.data_dir / "app.db")`; ảnh lưu dưới `settings.data_dir / "images"`). `app/main.py`: `app = create_app(load_settings())`. Static: `StaticFiles(directory=root/"static", html=True)` mount ở `/` **sau** mọi route `/api`.

Routes (mọi body lỗi `{"code","message"}`):

| Route | Hành vi |
|---|---|
| `GET /api/health` | `pipeline.info()` + `{"threshold"}` |
| `GET /api/persons` | `repo.list_persons(model_version)` + `enrolled: bool` |
| `POST /api/persons` JSON `{name}` | tên rỗng sau strip → 422 `INVALID_NAME`; trùng → 409 `NAME_TAKEN`; OK → 201 `{id,name}` |
| `DELETE /api/persons/{id}` | 404 `PERSON_NOT_FOUND`; xoá file ảnh đăng ký; 204 |
| `POST /api/persons/{id}/enroll` multipart `images` (lặp) | 404 nếu không có người; 0 ảnh hoặc > `max_images` → 422 `TOO_MANY_IMAGES` (0 ảnh: `NOT_ENOUGH_GOOD_FRAMES`); lưu mọi ảnh vào `images/enroll/<pid>/<uuid>_<i>.jpg` + `add_enroll_frame`; aggregate OK → `save_template` → 200 `{saved: true, template_id, frames}`; không → 422 `{code, message, frames}` |
| `POST /api/identify` multipart `images` + form `true_person_id` ("" = người lạ) | `true_person_id` không rỗng mà không có template hiện hành → 400 `INVALID_LABEL`; xử lý; lưu ảnh `best_index` vào `images/attempts/<uuid>.jpg`; rejected → `add_attempt(status="rejected")`, 200 `{attempt_id, status:"rejected", code, message, frames}`; scored → `score_all(aggregate.vector, current_templates)`, `add_attempt(...)`, 200 `{attempt_id, status:"scored", query_norm, threshold, top5:[{person_id,name,score}], matched_person_id (top1 nếu ≥ threshold, else null), correct: bool, frames}` |
| `GET /api/attempts` | list (scores rút gọn thành top5 kèm tên), mỗi phần tử có `stale: bool` (điểm genuine không thuộc template hiện hành) |
| `PATCH /api/attempts/{id}` JSON `{true_person_id?, excluded?}` | 404 nếu không có; `true_person_id` phải là `null` hoặc có mặt trong `scores` của attempt → nếu không 400 `INVALID_LABEL` |
| `GET /api/stats?target_far=0.01&threshold=<cfg>` | lọc `excluded`, chuyển thành `AttemptForStats`, `compute_stats(..., {pid: tid})` |
| `GET /api/images/{path:path}` | resolve dưới `data_dir/images`; ngoài thư mục đó hoặc không tồn tại → 404 |

`correct`: người lạ → `matched_person_id is None`; người đã biết → `matched_person_id == true_person_id`.

- [ ] **Step 1: Viết test thất bại `tests/test_api.py`** — `TestClient(create_app(settings_tmp, pipeline=FakePipeline(...), repo=Repo(tmp)))`; `FakePipeline.process` trả `ProcessResult` dựng sẵn theo hàng đợi do test đặt; `info()` trả dict cố định.

```python
def test_person_name_validation(client):
    assert client.post("/api/persons", json={"name": "  "}).status_code == 422
    assert client.post("/api/persons", json={"name": "An"}).status_code == 201
    assert client.post("/api/persons", json={"name": "An"}).json()["code"] == "NAME_TAKEN"

def test_enroll_success_then_identify_correct(client, fake):
    pid = client.post("/api/persons", json={"name": "An"}).json()["id"]
    fake.queue(ok_result(vector=unit(0)))
    assert client.post(f"/api/persons/{pid}/enroll", files=jpegs(5)).json()["saved"]
    fake.queue(ok_result(vector=unit(0)))
    r = client.post("/api/identify", files=jpegs(5), data={"true_person_id": str(pid)}).json()
    assert r["status"] == "scored" and r["matched_person_id"] == pid and r["correct"]

def test_enroll_failure_returns_frames(client, fake): ...  # fake trả aggregate NOT_ENOUGH_GOOD_FRAMES → 422, body có "frames" dài 5
def test_identify_rejected_is_logged(client, fake): ...    # rejected → status "rejected", GET /api/stats → n_rejected == 1
def test_identify_label_must_be_enrolled(client): ...       # người chưa có template → 400 INVALID_LABEL
def test_patch_label_validation(client, fake): ...          # PATCH true_person_id không có trong scores → 400; null → 200
def test_image_path_traversal(client):
    assert client.get("/api/images/../../config.toml").status_code == 404
    assert client.get("/api/images/%2e%2e/%2e%2e/config.toml").status_code == 404
def test_too_many_images(client): ...                       # 9 ảnh → 422 TOO_MANY_IMAGES
```

- [ ] **Step 2:** `uv run pytest tests/test_api.py -v` → FAIL. **Step 3:** implement `api.py`, `main.py`. **Step 4:** → PASS; chạy toàn bộ `uv run pytest -v` → PASS.
- [ ] **Step 5: Kiểm tra server thật:** `bash scripts/fetch_models.sh` (nếu chưa), `uv run uvicorn app.main:app --port 8000` rồi `curl -s localhost:8000/api/health` → JSON có `model_version` và `provider`. Ghi lại provider (CUDA hay CPU).
- [ ] **Step 6: Commit** `git commit -m "feat: REST API"`

---

### Task 7: Vendor FE + logic hướng dẫn thuần (`guidance.js`)

**Files:**
- Create: `scripts/fetch_vendor.sh`, `static/js/guidance.js`, `tests_js/guidance.test.mjs`

**Interfaces:**
- Produces (`static/vendor/` sau khi chạy script): `tasks-vision/vision_bundle.mjs`, `tasks-vision/wasm/*`, `face_landmarker.task`, `chart.umd.min.js`.
- Produces (`guidance.js`, ES module, không đụng DOM):
  - `export const CFG` = `{ oval:{cx:0.5, cy:0.45, w:0.45}, maxOffset:0.08, minRatio:0.70, maxRatio:1.05, maxYaw:15, maxPitch:15, maxRoll:10, minBrightness:70, maxBrightness:200, minSharpness:60, debounceMs:400, holdMs:1000, collectMs:1500, nFrames:5, minGap:4 }` (`minSharpness` là giá trị khởi điểm — Laplacian variance trên crop mặt resize rộng 128 px; log ra console để chỉnh)
  - `export const MESSAGES` = `{ NO_FACE:"Đưa khuôn mặt vào khung", MULTI:"Chỉ một người trong khung", MOVE_LEFT:"Dịch sang trái", MOVE_RIGHT:"Dịch sang phải", MOVE_UP:"Dịch lên trên", MOVE_DOWN:"Dịch xuống dưới", FAR:"Đưa mặt lại gần hơn", NEAR:"Lùi ra xa một chút", POSE:"Nhìn thẳng vào camera", DARK:"Thiếu sáng, hãy ra chỗ sáng hơn", BRIGHT:"Quá sáng", BLUR:"Giữ yên", OK:"Giữ nguyên…" }`
  - `export function poseFromMatrix(m: number[16]) -> {yaw, pitch, roll}` (độ; column-major: `yaw = atan2(-m[8], hypot(m[9], m[10]))`, `pitch = atan2(m[9], m[10])`, `roll = atan2(m[4], m[0])`)
  - `export function boxFromLandmarks(lms: {x,y}[]) -> {x1,y1,x2,y2}` (chuẩn hoá 0–1)
  - `export function evaluate({faces:[{box, pose}], brightness, sharpness}, cfg=CFG, mirror=true) -> {code}` — thứ tự ưu tiên như spec mục 10; `mirror=true` ⇒ trục x được lật (`x → 1−x`) trước khi so với oval, nên "trái/phải" đúng theo hình người dùng thấy. Lệch: `dx = cx_face − oval.cx` (sau mirror) > 0 ⇒ mặt đang ở bên phải màn hình ⇒ `MOVE_LEFT`. `dy > 0` (mặt thấp) ⇒ `MOVE_UP`. `ratio = (x2−x1)/oval.w`. `brightness`/`sharpness` `null` ⇒ bỏ qua kiểm tra đó.
  - `export class Debouncer(ms)` — `update(code, nowMs) -> shownCode` (đổi mã hiển thị chỉ khi mã mới giữ liên tục ≥ ms; mã đầu tiên hiện ngay)
  - `export class HoldTimer(ms)` — `update(isOk, nowMs) -> progress 0..1`; `isOk=false` ⇒ reset về 0
  - `export function selectFrames(cands: {idx, score}[], k, minGap) -> cands[]` — tham lam theo score giảm dần, bỏ ứng viên cách ứng viên đã chọn < minGap; trả về sắp theo `idx` tăng.

- [ ] **Step 1: `scripts/fetch_vendor.sh`** — dùng `npm pack @mediapipe/tasks-vision@1.3.0` và `npm pack chart.js@4.6.3` trong thư mục tạm, chép `package/vision_bundle.mjs` + `package/wasm/` → `static/vendor/tasks-vision/`, `package/dist/chart.umd.min.js` → `static/vendor/`; tải `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task` → `static/vendor/`. Chạy và `ls -R static/vendor` thấy đủ file.

- [ ] **Step 2: Viết test thất bại `tests_js/guidance.test.mjs`** (`node:test`, `node:assert`)

```js
const face = (cx, cy, w, pose = {yaw:0, pitch:0, roll:0}) =>
  ({ box: {x1: cx - w/2, x2: cx + w/2, y1: cy - w/2, y2: cy + w/2}, pose });
const ok = { brightness: 120, sharpness: 200 };

test("priority: no face, multi", () => {
  assert.equal(evaluate({faces: [], ...ok}).code, "NO_FACE");
  assert.equal(evaluate({faces: [face(.5,.45,.4), face(.2,.2,.1)], ...ok}).code, "MULTI");
});
test("mirror: face on raw-left appears on screen-right -> MOVE_LEFT", () => {
  assert.equal(evaluate({faces: [face(.3,.45,.4)], ...ok}).code, "MOVE_LEFT");
  assert.equal(evaluate({faces: [face(.3,.45,.4)], ...ok}, CFG, false).code, "MOVE_RIGHT");
});
test("distance then pose then light then blur", () => {
  assert.equal(evaluate({faces: [face(.5,.45,.2)], ...ok}).code, "FAR");
  assert.equal(evaluate({faces: [face(.5,.45,.5)], ...ok}).code, "NEAR");
  assert.equal(evaluate({faces: [face(.5,.45,.4,{yaw:25,pitch:0,roll:0})], ...ok}).code, "POSE");
  assert.equal(evaluate({faces: [face(.5,.45,.4)], brightness: 40, sharpness: 200}).code, "DARK");
  assert.equal(evaluate({faces: [face(.5,.45,.4)], brightness: 120, sharpness: 10}).code, "BLUR");
  assert.equal(evaluate({faces: [face(.5,.45,.4)], ...ok}).code, "OK");
});
test("debouncer holds new code 400ms", () => {
  const d = new Debouncer(400);
  assert.equal(d.update("FAR", 0), "FAR");
  assert.equal(d.update("OK", 100), "FAR");
  assert.equal(d.update("OK", 500), "OK");
});
test("hold timer resets", () => {
  const h = new HoldTimer(1000);
  h.update(true, 0); assert.equal(h.update(true, 500), 0.5);
  assert.equal(h.update(false, 600), 0); assert.equal(h.update(true, 700), 0);
});
test("selectFrames spaced", () => {
  const c = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19].map(i => ({idx: i, score: i === 10 || i === 11 ? 100 : i}));
  const r = selectFrames(c, 5, 4).map(x => x.idx);
  assert.equal(r.length, 5); assert.ok(r.includes(10) && !r.includes(11));
  for (let i = 1; i < r.length; i++) assert.ok(r[i] - r[i-1] >= 4);
});
test("poseFromMatrix identity is zero", () => {
  const p = poseFromMatrix([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  assert.ok(Math.abs(p.yaw) < 1e-9 && Math.abs(p.pitch) < 1e-9 && Math.abs(p.roll) < 1e-9);
});
```

- [ ] **Step 3:** `node --test tests_js/` → FAIL. **Step 4:** implement `guidance.js`. **Step 5:** → PASS.
- [ ] **Step 6: Commit** `git commit -m "feat: vendored FE libs and pure guidance logic"`

---

### Task 8: `capture.js` + trang Đăng ký

**Files:**
- Create: `static/js/capture.js`, `static/js/api.js`, `static/index.html`, `static/enroll.html`, `static/js/enroll.js`, `static/css/style.css`

**Interfaces:**
- Consumes: `guidance.js` (Task 7), API Task 6.
- Produces (`capture.js`): `export class FaceCapture { constructor(videoEl, overlayCanvas, { onGuide(code, message, progress), onFrames(blobs: Blob[]) }); async init(); start(); stop(); }`
  - `init`: `FilesetResolver.forVisionTasks("/vendor/tasks-vision/wasm")`; `FaceLandmarker.createFromOptions` với `modelAssetPath: "/vendor/face_landmarker.task"`, `runningMode: "VIDEO"`, `numFaces: 2`, `outputFacialTransformationMatrixes: true`; thử `delegate: "GPU"` rồi `"CPU"`; camera `getUserMedia({video:{width:640,height:480,facingMode:"user"}})`.
  - Vòng lặp `requestAnimationFrame`, xử lý tối đa ~15 fps; brightness = trung bình xám, sharpness = phương sai Laplacian 3×3 tính trên crop mặt resize rộng 128 px (canvas ẩn); `evaluate` → `Debouncer` → `HoldTimer`.
  - Khi progress = 1: chuyển sang thu thập trong `collectMs`; mỗi frame đạt OK được chụp vào canvas 640×480 **không lật** và lưu `{idx, score = sharpness × (1 − (|yaw|+|pitch|)/90), blob-pending}`; mất OK → hủy thu thập, quay về hướng dẫn. Hết `collectMs` → `selectFrames(..., nFrames, minGap)` → `canvas.toBlob("image/jpeg", 0.9)` → `onFrames(blobs)`, rồi `stop()` (trang gọi `start()` lại khi muốn quét tiếp). Nếu < `nFrames` ứng viên → gửi số có được (server cần ≥ 2 hợp lệ).
  - Video hiển thị `transform: scaleX(-1)`; overlay vẽ oval theo `CFG.oval` (đỏ khi chưa OK, xanh khi OK) và cung tiến độ.
  - `console.debug` brightness/sharpness/pose mỗi giây để chỉnh ngưỡng.
- Produces (`api.js`): `getPersons()`, `createPerson(name)`, `deletePerson(id)`, `enroll(id, blobs)`, `identify(blobs, truePersonId|null)`, `getAttempts()`, `patchAttempt(id, patch)`, `getStats(targetFar, threshold)`, `getHealth()` — mỗi hàm trả JSON; lỗi HTTP ném `Error` có `code`, `message`, `body`.
- Trang `enroll.html`: form tạo người; danh sách người (tên, đã đăng ký chưa, nút Đăng ký / Đăng ký lại / Xoá có `confirm`); khi đăng ký: hiện video + oval + dòng hướng dẫn; nhận `onFrames` → "Đang xử lý…" → `enroll` → bảng kết quả 5 frame (ảnh thu nhỏ từ blob, accepted, message, norm, det_score) + "Đã lưu" hoặc message lỗi + nút "Quét lại". `index.html`: link tới 3 trang + `getHealth()` (model_version, provider).

- [ ] **Step 1: Implement các file trên.**
- [ ] **Step 2: Kiểm thử tay** (server chạy, mở `http://localhost:8000/enroll.html`), checklist — từng mục phải đúng:
  - Không có mặt → "Đưa khuôn mặt vào khung"; dịch mặt sang **trái màn hình** → nhận "Dịch sang phải".
  - Lại quá gần / quá xa / quay đầu → "Lùi ra xa một chút" / "Đưa mặt lại gần hơn" / "Nhìn thẳng vào camera".
  - Thông báo không nhấp nháy; oval xanh + tiến độ đầy sau ~1 s; quay đi giữa chừng → reset.
  - Một lần quét gửi đúng 1 request với 5 ảnh (DevTools Network), ảnh không bị lật; server trả "Đã lưu"; danh sách hiện "đã đăng ký".
  - Che camera khi đang thu thập → không gửi; dừng server → hiện lỗi, có nút quét lại.
- [ ] **Step 3: Commit** `git commit -m "feat: capture module and enroll page"`

---

### Task 9: Trang Nhận diện

**Files:**
- Create: `static/identify.html`, `static/js/identify.js`

**Interfaces:**
- Consumes: `FaceCapture`, `api.js`.

- [ ] **Step 1: Implement** — dropdown "Người đang test" chỉ gồm người `enrolled` + "Người lạ"; nút "Bắt đầu quét" bị khoá tới khi chọn; thanh trượt ngưỡng (−0.2…1.0, bước 0.01, mặc định `health.threshold`) chỉ đổi cách hiển thị kết luận phía client; sau mỗi lần quét: nếu `status=rejected` → hiện message + frames; nếu `scored` → bảng top-5 (tên, điểm 3 chữ số thập phân), norm query, kết luận theo ngưỡng của thanh trượt ("Nhận là X" / "Không nhận ra") và **ĐÚNG/SAI** so với nhãn (tính lại phía client theo cùng định nghĩa `correct` ở Task 6); nút "Quét tiếp" giữ nguyên người đang test.
- [ ] **Step 2: Kiểm thử tay:** đăng ký 2 người (hoặc 1 người + test "Người lạ" bằng người chưa đăng ký); mỗi người quét 3 lần → kết luận hiện đúng; kéo thanh trượt lên 0.95 → kết luận chuyển "Không nhận ra"/SAI cho người đã đăng ký; `GET /api/attempts` có đủ bản ghi.
- [ ] **Step 3: Commit** `git commit -m "feat: identify page"`

---

### Task 10: Trang Thống kê + README

**Files:**
- Create: `static/stats.html`, `static/js/stats.js`, `README.md`

**Interfaces:**
- Consumes: `getStats`, `getAttempts`, `patchAttempt`, `getPersons`; Chart.js UMD (`/vendor/chart.umd.min.js`, global `Chart`).

- [ ] **Step 1: Implement**
  - Ô số liệu: số attempt / scored / rejected, FTA (kèm chia theo lý do), số genuine/impostor, EER @ ngưỡng, ngưỡng tại FAR mục tiêu (dropdown 0.1% / 1% / 5%), rank-1, tỷ lệ nhận nhầm, tỷ lệ người lạ bị nhận nhầm tại ngưỡng (ô nhập, mặc định config).
  - Cảnh báo cỡ mẫu: "Chỉ có N điểm impostor — FAR dưới {min_measurable_far} không đo được"; khi `eer` null → "Chưa đủ dữ liệu (cần cả người đã đăng ký và người khác/người lạ)".
  - Biểu đồ 1: histogram genuine vs impostor chồng lên nhau (bar, 2 màu, trục x là tâm ô), vạch dọc tại ngưỡng đang chọn.
  - Biểu đồ 2: FAR, FRR, FRR toàn trình theo ngưỡng (line).
  - Bảng log: ảnh thu nhỏ (`/api/images/...`), thời gian, nhãn (dropdown sửa: "Người lạ" + những người có trong top5/scores của attempt), top-1 + điểm, trạng thái (scored/rejected + lý do), nhãn "template cũ" nếu `stale`, checkbox "loại khỏi thống kê"; mọi thay đổi gọi `patchAttempt` rồi tải lại số liệu.
  - `README.md`: các lệnh setup (`uv sync --group dev`, `bash scripts/fetch_models.sh`, `uv run --group export python scripts/export_adaface.py`, `bash scripts/fetch_vendor.sh`), chạy server, chạy test (`uv run pytest`, `node --test tests_js/`), quy trình đánh giá gợi ý (mỗi người đăng ký 1 lần, quét ≥ 10 lần ở nhiều điều kiện ánh sáng; ≥ 3 người lạ), ghi chú license (weights chỉ dùng nghiên cứu).
- [ ] **Step 2: Kiểm thử tay:** với dữ liệu từ Task 9 — số trên trang khớp với `curl localhost:8000/api/stats`; đổi nhãn một attempt → số liệu cập nhật; đánh "loại" → n_attempts giảm 1; DB trống (xoá `data/app.db`, khởi động lại) → trang hiện "Chưa đủ dữ liệu", không lỗi JS.
- [ ] **Step 3: Chạy toàn bộ test:** `uv run pytest -v && node --test tests_js/` → PASS.
- [ ] **Step 4: Commit** `git commit -m "feat: stats page and README"`
