# Server-Side Capture and Guidance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move face guidance, frame selection and quality gating from the browser (MediaPipe) to the face service. The service gets a WebSocket stream endpoint and voiceprint-style REST endpoints, all behind `x-api-key`.

**Architecture:** One per-frame pipeline: read frame → SCRFD → `assess()` → AdaFace in collect only. Both REST uploads and the WS state machine (`StreamSession`) feed it. A `FaceService` turns a collected vector into enroll/search results (spec §6) and logs attempts exactly as `/api/identify` did, so the Stats page keeps working. The demo pages become thin WS clients that draw the oval sent by the server.

**Tech Stack:** FastAPI (+ Starlette WebSocket), SQLite, numpy, OpenCV (`solvePnP`, Laplacian), onnxruntime (SCRFD, AdaFace IR-101). Vanilla ES modules for the demo pages. pytest + `fastapi.testclient`, `node --test`, Playwright for one headless smoke run.

**Spec:** [docs/superpowers/specs/2026-12-10-server-side-capture-design.md](../specs/2026-12-10-server-side-capture-design.md)

**Base branch:** `feat/users` (not yet merged into `main`). Branch from it.

## Global Constraints

- **Auth:** every route except static files and `/api/health` requires `x-api-key`. Keys come from `api_keys` in config, or from env `FACE_API_KEYS` (comma-separated), which overrides config when set. No real key is ever committed.
  - Errors: HTTP `401 UNAUTHORIZED`. The WS gets the same HTTP 401 at the handshake, with no socket opened (spec §4.1).
- **`demo_mode` (default `false`):** a request without a key is allowed only when it is same-origin, meaning the `Origin` header is absent or its host:port equals the request `Host`.
- **Field checks are presence only** (spec §3.1).
  - A missing or empty required field → `422 INVALID_REQUEST` with `detail: "missing <field>"`.
  - Required: WS `mode` (+ `user_id` when enroll); `POST /faces` `user_id` + `images`; `POST /faces/search` `images`.
  - Unknown fields and fields that don't apply to the mode are ignored.
  - Values are read leniently and never rejected:
    - `mode`: `enroll` (case-insensitive), anything else → search;
    - `user_id`: any non-empty string;
    - `name`: trimmed, cut to 100 chars, empty → `user_id`;
    - `overwrite` / `hints`: `true|1|yes` → true;
    - `top_k`: int clamped to 1–20, unparseable → 5.
  - `user_id` is never used in a file path. Enrollment images go to `enroll/<sha256(user_id)[:16]>/`.
  - `USER_ID_RE`, `parse_user_id`, `INVALID_USER_ID` and `INVALID_NAME` are removed.
- **Frame limits (WS):**

  | Setting | Value |
  |---|---|
  | `max_frame_bytes` | 300000 |
  | `max_frame_side` | 1920 (read from the image header, before decode) |
  | `max_bad_frames` | 5 consecutive |
  | Normalization | downscale only, long side ≤ `collect_long_side` 640 |

- **Resolution hints:** sent only when `hints=true`.
  - Guide: `{long_side: 320, quality: 0.6}`.
  - Collect: `{long_side: 640, quality: 0.85}`.
- **WS limits:**

  | Limit | Value | On breach |
  |---|---|---|
  | Connection lifetime | 60 s | `TIMEOUT` / `4408` |
  | Idle (no frame received) | 10 s | `IDLE` / `4408` |
  | Connections per key | 20 | HTTP `429` at the handshake |
  | Missing required field | — | HTTP `422 INVALID_REQUEST` at the handshake |
  | `FACE_EXISTS` at connect | — | HTTP `409` at the handshake |
  | `FACE_EXISTS` race at save | — | `error`, close `4409` |
  | `max_bad_frames` reached | — | `error`, close `4400` |
  | Normal result | — | close `1000` |

  Handshake rejections use `WebSocket.send_denial_response(JSONResponse(...))`, the ASGI `websocket.http.response` extension. Starlette 1.7 and every uvicorn 0.54 WS backend support it, and `TestClient` raises `WebSocketDenialResponse` for it. Close codes are used only after `accept()`.

- **State machine:**

  | Parameter | enroll | search |
  |---|---|---|
  | `settle_ms` | 1000 | 300 |
  | `collect_ms` | 1500 | 1000 |
  | `collect_max_ms` | 3000 | 2500 |
  | `lose_ms` | 200 | 300 |
  | `min_frames` | 3 | 3 |
  | `min_face_px` | 80 | 40 |
  | yaw / pitch / roll (°) | 15 / 15 / 10 | 30 / 25 / 25 |
  | Brightness | 70–200 | 50–220 |

  Shared values:
  - `consistency_min` 0.5; abort when ≥ 2 outliers or ≥ 1/3 of frames are outliers;
  - IoU continuity `< 0.3` counts as a break;
  - `top_k_frames` 3, `threshold` 0.4, `min_norm` 15, `det_score_min` 0.6, `background_ratio` 0.6.
- **Enroll oval:** `target = {cx: 0.5, cy: 0.45, w: 0.45, aspect: 1.3}` in mirrored, normalized coordinates, with `max_offset` 0.08, `min_ratio` 0.70 and `max_ratio` 1.05. Task 9 recalibrates these for SCRFD boxes.
- **Guide codes and default messages:** copied verbatim from spec §4.3. `message` is Vietnamese; `detail` is English and meant for developers only.
- **Copy for the new `RejectCode` values:**

  | Code | Message |
  |---|---|
  | `FACE_EXISTS` | "Người dùng này đã có khuôn mặt" |
  | `UNAUTHORIZED` | "Thiếu hoặc sai API key" |
  | `INVALID_REQUEST` | "Yêu cầu không hợp lệ" |
  | `TIMEOUT` | "Không lấy được ảnh đạt chuẩn, vui lòng thử lại" |
  | `IDLE` | "Không nhận được ảnh từ camera" |
  | `TOO_MANY_CONNECTIONS` | "Quá nhiều kết nối đồng thời" |
  | `FRAME_TOO_LARGE` | "Ảnh quá lớn" |

- **Result JSON shapes:** exactly as spec §6. REST omits `"type"`.
- **Removed:**
  - routes `/api/users*` and `/api/identify`;
  - MediaPipe (`static/js/capture.js`, `static/js/guidance.js`, the MediaPipe part of `scripts/fetch_vendor.sh`);
  - `static/js/session.js` and its `tests_js` file.
- **Kept unchanged:** `/api/attempts`, `PATCH /api/attempts/{id}`, `/api/stats`, `/api/images/…` (now behind auth), and the DB schema.

### Plan-level decisions (the spec leaves these open or conflicts)

- **Pose uses `cv2.solvePnP` instead of the spec's closed-form formulas.** It fits a fixed 5-point 3D model (Task 3), with roll taken from the eye vector. Spec §5.1 step 5 calls its formulas approximate and requires calibration anyway. `solvePnP` gives pitch without a hand-tuned curve. A constant `pitch_offset` (Task 9) removes the model's bias.
- **REST uploads skip the oval part of step 4** (`MOVE_*`, ratio-based `FAR`/`NEAR`). Uploaded photos are not framed to an oval, and alignment makes position irrelevant to the embedding. Everything else applies: `min_face_px`, `EDGE`, pose, brightness, blur, norm, consistency.
- **REST has its own limits:** `max_upload_bytes` 8 MB and `max_upload_side` 4096. With the WS limits (300 KB, 1920 px), ordinary phone photos would be rejected. The bomb protection (reading the header before decode) is the same.
- **REST minimum good frames is `min_good_frames` (2)**, matching the spec's "2–8 images" curl comment. The stream uses the profile's `min_frames` (3).
- **REST consistency failure:** returns `422 NOT_ENOUGH_GOOD_FRAMES` with `main_reason: "MULTI"`.
- **Search attempts are logged for:** every `result`, every REST search (both scored and rejected), and a WS search that ends in `TIMEOUT`, logged as rejected with its `main_reason`. They are not logged for `IDLE` or a client disconnect. This keeps FTA in the Stats page meaningful.
- **IoU break in COLLECT** shows code `MULTI` with detail `"face jumped (IoU 0.xx < 0.30)"`.
- **The demo identify page no longer auto-retries** (`session.js` is removed). One WS connection gives one result, and a "Quét lại" button opens a new one.

## Review Focus

1. **Mirror direction.** A face to the right of the oval on the mirrored preview must get `MOVE_LEFT`. Box `x` must be flipped before comparing with `target`. Pinned in Task 4.
2. **Portrait frames (480×640).** The oval radius is computed in pixels (`ry = rx·aspect`). Normalization must keep orientation. Pinned in Tasks 2 and 4.
3. **Client disconnect or slow client.** The WS handler must release its slot in the per-key connection counter on every exit path: result, error, timeout, or the client dropping mid-processing. Pinned in Task 8.
4. **`FACE_EXISTS` race.** It is checked at connect time and again at save time, so two `overwrite=false` enrolls for the same `user_id` cannot both succeed. Pinned in Task 7.
5. **Odd `user_id` values.** With no format check, ids containing `/`, `..`, spaces or unicode must round-trip through enroll, `GET /faces` and `DELETE /faces/{user_id}`, and must never escape `images_root`. Pinned in Task 7.
6. **`user_ids` filter.** Ids that are not enrolled are ignored. An all-unknown filter gives `no_match` with empty `results`. The logged attempt still holds every user's score. Pinned in Task 7.

---

### Task 1: Settings for stream profiles, auth and frame limits

**Files:**
- Modify: `app/config.py`, `config.toml`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `Target(cx: float, cy: float, w: float, aspect: float)`, a frozen dataclass.
  - `StreamProfile`, a frozen dataclass with fields:
    - timing: `settle_ms`, `collect_ms`, `collect_max_ms`, `lose_ms`, `min_frames`;
    - size and pose: `min_face_px`, `max_yaw`, `max_pitch`, `max_roll`;
    - photometry: `min_brightness`, `max_brightness`, `min_sharpness`;
    - oval: `target: Target | None`, `max_offset`, `min_ratio`, `max_ratio`.
  - New `Settings` fields:
    - auth: `api_keys: list[str] = []`, `demo_mode = False`;
    - matching: `consistency_min = 0.5`, `iou_min = 0.3`, `pitch_offset = 0.0`;
    - stream frame limits: `max_frame_bytes = 300000`, `max_frame_side = 1920`, `max_bad_frames = 5`;
    - upload limits: `max_upload_bytes = 8_000_000`, `max_upload_side = 4096`;
    - resolution: `collect_long_side = 640`, `collect_quality = 0.85`, `guide_long_side = 320`, `guide_quality = 0.6`;
    - stream limits: `stream_timeout_s = 60`, `stream_idle_s = 10`, `max_connections_per_key = 20`;
    - profiles: `stream_enroll: StreamProfile`, `stream_search: StreamProfile`.
  - `Settings.profile(mode: Literal["enroll", "search"]) -> StreamProfile`.
  - Removed fields: `min_face_px`, `identify_min_face_px`, `identify_min_good_frames`. Kept: `min_good_frames`, `top_k_frames`, `max_images`, `det_size`, `background_ratio`, `det_score_min`, `det_count_thresh`.
  - Defaults:
    - enroll: profile values from Global Constraints, `min_sharpness = 40.0`, and the target values;
    - search: Global Constraints values, `min_sharpness = 20.0`, `target = None`, and `max_offset`/`min_ratio`/`max_ratio` set to the enroll values (unused).

- [ ] **Step 1: Write failing tests**

```python
def test_stream_profiles_defaults():
    s = Settings()
    e, q = s.profile("enroll"), s.profile("search")
    assert (e.settle_ms, e.collect_ms, e.collect_max_ms, e.lose_ms, e.min_frames) == (1000, 1500, 3000, 200, 3)
    assert (q.settle_ms, q.collect_ms, q.collect_max_ms, q.lose_ms, q.min_frames) == (300, 1000, 2500, 300, 3)
    assert e.target == Target(0.5, 0.45, 0.45, 1.3) and q.target is None
    assert (e.min_face_px, q.min_face_px) == (80, 40)

def test_stream_table_overrides_and_rejects_unknown(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[stream.enroll]\nsettle_ms = 5\ntarget = { cx = 0.5, cy = 0.4, w = 0.5, aspect = 1.2 }\n')
    s = load_settings(p)
    assert s.stream_enroll.settle_ms == 5 and s.stream_enroll.target.cy == 0.4
    assert s.stream_enroll.collect_ms == 1500          # untouched keys keep defaults
    p.write_text('[stream.enroll]\nbogus = 1\n')
    with pytest.raises(ValueError):
        load_settings(p)

def test_api_keys_env_overrides(tmp_path, monkeypatch):
    p = tmp_path / "c.toml"; p.write_text('api_keys = ["a"]\n')
    assert load_settings(p).api_keys == ["a"]
    monkeypatch.setenv("FACE_API_KEYS", " k1, ,k2 ")
    assert load_settings(p).api_keys == ["k1", "k2"]

def test_repo_config_loads():
    s = load_settings()               # the committed config.toml must parse
    assert s.profile("enroll").target is not None
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv run pytest tests/test_config.py -q`
Expected: FAIL (`ImportError: Target`, or `AttributeError: profile`).

- [ ] **Step 3: Implement in `app/config.py`**

  `load_settings` pops `stream` from the parsed TOML before the unknown-key check:
  - Each of `stream.enroll` and `stream.search` is merged over its default profile.
  - Unknown keys inside them, or any other sub-table under `stream`, raise `ValueError`.
  - `target` is converted to a `Target`.

  `FACE_API_KEYS`, when present and non-empty after stripping, replaces `api_keys`. Remove the three dropped fields and update existing tests that used them. `grep -rn "identify_min\|min_face_px" app tests` must show only profile uses.

- [ ] **Step 4: Rewrite `config.toml`** following spec §10, plus:
  - `[stream.enroll]` keys `min_brightness`, `max_brightness`, `min_sharpness`, `target`, `max_offset`, `min_ratio`, `max_ratio`;
  - `demo_mode = false` with a comment saying to set it to `true` for the local demo pages;
  - `api_keys = []` with the comment from spec §10.

  Keep the existing model and path keys.

- [ ] **Step 5: Run the tests and see them pass**

Run: `uv run pytest tests/test_config.py -q`
Expected: PASS. Then run `uv run pytest -q`. Failures in `test_service.py` and `test_api.py` that come from the removed fields are expected here and are fixed in Tasks 5 and 7. Note them in the ledger.

- [ ] **Step 6: Commit**

```bash
git add app/config.py config.toml tests/test_config.py
git commit -m "feat(config): stream profiles, auth keys, frame limits"
```

---

### Task 2: Frame intake (header check, decode, normalize)

**Files:**
- Create: `app/pipeline/frame.py`
- Modify: `app/pipeline/types.py`
- Test: `tests/test_frame.py`

**Interfaces:**
- Produces, in `types.py`:
  - `class FrameCode(str, Enum)` with members `NO_FACE, MULTI, EDGE, FAR, NEAR, MOVE_LEFT, MOVE_RIGHT, MOVE_UP, MOVE_DOWN, POSE, DARK, BRIGHT, BLUR, LOW_QUALITY, INVALID_IMAGE, FRAME_TOO_LARGE, OK`;
  - `FRAME_MESSAGES: dict[FrameCode, str]`, copied verbatim from spec §4.3. `NEAR` is "Lùi ra xa một chút", without the "(chỉ enroll)" suffix.
- Produces, in `frame.py`:
  - `image_size(data: bytes) -> tuple[int, int] | None`: `(w, h)` from the JPEG SOFn marker (any `0xC0–0xCF` except `C4`, `C8`, `CC`) or the PNG IHDR. Returns `None` for anything else or for truncated data.
  - `@dataclass Frame(img: np.ndarray, src_w: int, src_h: int, detail: str | None)`. `img` is BGR, downscaled so its long side is ≤ `long_side` and never upscaled. `detail` is the aspect warning, or `None`.
  - `@dataclass FrameError(code: FrameCode, detail: str)`.
  - `read_frame(data: bytes, *, max_bytes: int, max_side: int, long_side: int) -> Frame | FrameError`.
  - `aspect_detail(w: int, h: int) -> str | None`. Returns `"unusual aspect ratio 1.07, image may be stretched"` (ratio = long/short, two decimals) unless long/short is within ±3% of 4/3, 16/9 or 1.

- [ ] **Step 1: Write failing tests**

```python
def jpg(w, h): return cv2.imencode(".jpg", np.full((h, w, 3), 128, np.uint8))[1].tobytes()
KW = dict(max_bytes=300_000, max_side=1920, long_side=640)

@pytest.mark.parametrize("w,h,out", [(640, 480, (640, 480)), (480, 640, (480, 640)),
                                     (1280, 720, (640, 360)), (320, 240, (320, 240))])
def test_normalizes_keeping_orientation(w, h, out):
    f = read_frame(jpg(w, h), **KW)
    assert (f.img.shape[1], f.img.shape[0]) == out and (f.src_w, f.src_h) == (w, h)

def test_header_size_png_and_garbage():
    assert image_size(jpg(33, 17)) == (33, 17)
    assert image_size(cv2.imencode(".png", np.zeros((5, 7, 3), np.uint8))[1].tobytes()) == (7, 5)
    assert image_size(b"\xff\xd8garbage") is None

def test_too_large_by_bytes_or_side():
    assert read_frame(b"\xff\xd8" + b"0" * 300_001, **KW).code == FrameCode.FRAME_TOO_LARGE
    assert read_frame(jpg(2000, 100), **KW).code == FrameCode.FRAME_TOO_LARGE

def test_header_bomb_rejected_without_decode(monkeypatch):
    data = bytearray(jpg(64, 64))
    i = data.index(b"\xff\xc0")                       # SOF0: len(2) precision(1) height(2) width(2)
    data[i + 5:i + 9] = (20000).to_bytes(2, "big") * 2
    monkeypatch.setattr(cv2, "imdecode", lambda *a: pytest.fail("decoded a bomb"))
    assert read_frame(bytes(data), **KW).code == FrameCode.FRAME_TOO_LARGE

def test_invalid_image():
    assert read_frame(b"not an image", **KW).code == FrameCode.INVALID_IMAGE

def test_aspect_detail():
    assert aspect_detail(640, 480) is None and aspect_detail(480, 640) is None and aspect_detail(1280, 720) is None
    assert aspect_detail(640, 600) == "unusual aspect ratio 1.07, image may be stretched"
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv run pytest tests/test_frame.py -q`
Expected: FAIL (`ModuleNotFoundError: app.pipeline.frame`).

- [ ] **Step 3: Implement `FrameCode`, `FRAME_MESSAGES` and `frame.py`**

  The `FRAME_TOO_LARGE` detail strings are:
  - `"frame 2000x100 exceeds max_frame_side 1920"`;
  - `"frame 300001 bytes exceeds max_frame_bytes 300000"`.

  Use `cv2.INTER_AREA` when downscaling.

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest tests/test_frame.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/pipeline/frame.py app/pipeline/types.py tests/test_frame.py
git commit -m "feat(pipeline): frame intake with header-based size limits and normalization"
```

---

### Task 3: Pose from 5 landmarks, and photometry on the aligned crop

**Files:**
- Create: `app/pipeline/pose.py`, `app/pipeline/photometry.py`
- Test: `tests/test_pose.py`, `tests/test_photometry.py`

**Interfaces:**
- Produces:
  - `@dataclass Pose(yaw: float, pitch: float, roll: float)`, in degrees.
  - `MODEL_5PT: np.ndarray[5, 3]`, in this point order: image-left eye, image-right eye, nose, mouth-left, mouth-right. Units are 112-template px; y points down and z points away from the camera:
    ```
    (-17.6, -20.3, 0), (17.6, -20.3, 0), (0, 0, -12), (-14.6, 20.4, 0), (14.6, 20.4, 0)
    ```
  - `estimate_pose(kps: np.ndarray, img_w: int, img_h: int) -> Pose`:
    - `cv2.solvePnP(MODEL_5PT, kps, K, None, flags=cv2.SOLVEPNP_EPNP)` with `K` = focal `max(img_w, img_h)` and principal point at the image centre;
    - yaw and pitch come from the rotation matrix (`cv2.RQDecomp3x3`);
    - roll = `degrees(atan2(R_eye.y − L_eye.y, R_eye.x − L_eye.x))`.
  - `brightness(gray: np.ndarray) -> float`: the mean.
  - `sharpness(gray: np.ndarray) -> float`: `cv2.Laplacian(gray, cv2.CV_64F).var()`.

- [ ] **Step 1: Write failing tests**

```python
def project(yaw, pitch, roll, w=640, h=480):
    rx, ry, rz = np.radians([pitch, yaw, roll])
    R = cv2.Rodrigues(np.array([0, 0, rz]))[0] @ cv2.Rodrigues(np.array([0, ry, 0]))[0] @ cv2.Rodrigues(np.array([rx, 0, 0]))[0]
    K = np.array([[max(w, h), 0, w / 2], [0, max(w, h), h / 2], [0, 0, 1]], float)
    pts, _ = cv2.projectPoints(MODEL_5PT * 3.0, cv2.Rodrigues(R)[0], np.array([0, 0, 600.0]), K, None)
    return pts.reshape(5, 2).astype(np.float32)

@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (20, 0, 0), (-25, 0, 0), (0, 15, 0), (0, -15, 0), (0, 0, 10), (15, 10, 5)])
def test_pose_round_trip(yaw, pitch, roll):
    p = estimate_pose(project(yaw, pitch, roll), 640, 480)
    assert abs(abs(p.yaw) - abs(yaw)) < 3 and abs(abs(p.pitch) - abs(pitch)) < 3 and abs(abs(p.roll) - abs(roll)) < 3

def test_photometry():
    flat = np.full((112, 112), 90, np.uint8)
    noise = np.random.default_rng(0).integers(0, 256, (112, 112), dtype=np.uint8)
    assert brightness(flat) == 90 and sharpness(flat) == 0
    assert sharpness(noise) > 1000
```

The tests compare absolute values, so the sign convention is left to the implementer.

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv run pytest tests/test_pose.py tests/test_photometry.py -q`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement both modules**

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest tests/test_pose.py tests/test_photometry.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/pipeline/pose.py app/pipeline/photometry.py tests/test_pose.py tests/test_photometry.py
git commit -m "feat(pipeline): 5-point pose via solvePnP, brightness and sharpness"
```

---

### Task 4: `assess()`, the per-frame checks of spec §5.1 steps 2–6 and §4.4

**Files:**
- Create: `app/pipeline/assess.py`, `tests/fakes.py`
- Test: `tests/test_assess.py`

**Interfaces:**
- Consumes: `FrameCode` (Task 2), `estimate_pose`, `brightness`, `sharpness` (Task 3), `StreamProfile`/`Target`/`Settings` (Task 1), `Detection`, `align_face`.
- Produces:
  - `@dataclass Assessment(code: FrameCode, box: list[float] | None, det: Detection | None, aligned: np.ndarray | None, detail: str | None)`.
    - `box` is the normalized `[x1, y1, x2, y2]` of the main face on the frame as received (not mirrored), rounded to 3 decimals.
    - `aligned` is the 112×112 BGR crop, set only when the frame reaches the photometry checks.
  - `assess(img, dets, prof, s, *, phase: Literal["guide", "collect"], use_target: bool = True) -> Assessment`.

    The order is fixed, and the first failing check wins:
    1. Count faces with `det_count_thresh` after the `background_ratio` filter. Zero → `NO_FACE`, more than one → `MULTI`. The main face with `score < det_score_min` → `NO_FACE`.
    2. Box outside `[0, w] × [0, h]` → `EDGE`.
    3. Only if `use_target` and `prof.target`:
       - mirror the x coordinates (`x1' = 1 − x2/w`, `x2' = 1 − x1/w`);
       - `dx = centre_x' − cx`, `dy = centre_y/h − cy`;
       - if `|dx|` or `|dy|` > `max_offset`, report the larger axis: `dx > 0` → `MOVE_LEFT`, `dx < 0` → `MOVE_RIGHT`, `dy > 0` → `MOVE_UP`, `dy < 0` → `MOVE_DOWN`;
       - `ratio = (x2' − x1') / target.w`: below `min_ratio` → `FAR`, above `max_ratio` → `NEAR`.
    4. Face width in px below the effective `min_face_px` → `FAR`. In `guide`, the effective value is `prof.min_face_px × min(1, long_side(img) / s.collect_long_side)`. In `collect` it is `prof.min_face_px` itself. When the frame's long side < `collect_long_side`, `detail` is `"frame {w}x{h}: face {px}px < min_face_px {min}"`.
    5. Pose (with `pitch − s.pitch_offset`) over the limits → `POSE`.
    6. Align, convert to grey, then check brightness → `DARK`/`BRIGHT`, and sharpness → `BLUR`.
    7. Otherwise `OK`. AdaFace and `LOW_QUALITY` are not part of `assess()`.

- Produces, in `tests/fakes.py` (used by Tasks 5, 7, 8):
  - `face_det(img_w, img_h, cx=0.5, cy=0.45, width=None, score=0.9) -> Detection`. `cx` is in **mirrored** coordinates, like `target`. `width` defaults to `0.85 × target.w × img_w`. Box height is `1.25 × width`. `kps` is `ARCFACE_TEMPLATE` scaled by `width/112 × 1.4` and placed so its centre sits at the box centre (a frontal face).
  - `noise_jpeg(w=640, h=480, mean=128, seed=0) -> bytes`: a textured mid-grey JPEG at quality 90. It is sharp and passes the brightness check.
  - `class FakePipeline` with:
    - `.detect(img)`: returns `self.dets(img)` if set, otherwise `[face_det(w, h)]`;
    - `.embed(aligned_list)`: pops `(vector, norm)` from the `self.vectors` queue, defaulting to `(unit(0), 30.0)`;
    - `.info()`: returns `{"model_version": "test-v1", "provider": "FakeProvider"}`;
    - `.detect_calls` and `.embed_calls` counters.

- [ ] **Step 1: Write failing tests**

```python
S = Settings(); E = S.profile("enroll"); Q = S.profile("search")
def img(w=640, h=480): return cv2.imdecode(np.frombuffer(noise_jpeg(w, h), np.uint8), cv2.IMREAD_COLOR)

def test_ok_frontal_in_oval():
    i = img(); a = assess(i, [face_det(640, 480)], E, S, phase="collect")
    assert a.code == FrameCode.OK and a.aligned.shape == (112, 112, 3)

@pytest.mark.parametrize("cx,cy,code", [(0.65, 0.45, "MOVE_LEFT"), (0.35, 0.45, "MOVE_RIGHT"),
                                        (0.5, 0.60, "MOVE_UP"), (0.5, 0.30, "MOVE_DOWN")])
def test_directions_are_in_mirrored_view(cx, cy, code):
    assert assess(img(), [face_det(640, 480, cx=cx, cy=cy)], E, S, phase="guide").code == code

def test_portrait_frame_ok():
    assert assess(img(480, 640), [face_det(480, 640)], E, S, phase="collect").code == FrameCode.OK

def test_far_near_by_oval_ratio():
    assert assess(img(), [face_det(640, 480, width=0.5 * 0.45 * 640)], E, S, phase="guide").code == FrameCode.FAR
    assert assess(img(), [face_det(640, 480, width=1.2 * 0.45 * 640)], E, S, phase="guide").code == FrameCode.NEAR

def test_search_ignores_position_and_rest_skips_target():
    d = face_det(640, 480, cx=0.2, cy=0.6, width=60)
    assert assess(img(), [d], Q, S, phase="collect").code == FrameCode.OK
    assert assess(img(), [face_det(640, 480, cx=0.2)], E, S, phase="collect", use_target=False).code == FrameCode.OK

def test_min_face_px_scaled_in_guide_only():
    small, d = img(320, 240), face_det(320, 240, width=60)
    p = replace(E, target=None)
    assert assess(small, [d], p, S, phase="guide").code == FrameCode.OK      # 60 ≥ 80*0.5
    a = assess(small, [d], p, S, phase="collect")
    assert a.code == FrameCode.FAR and a.detail == "frame 320x240: face 60px < min_face_px 80"

def test_multi_background_edge_lowscore():
    main, bg = face_det(640, 480), face_det(640, 480, cx=0.9, width=50)
    assert assess(img(), [main, bg], E, S, phase="guide").code == FrameCode.OK
    assert assess(img(), [main, face_det(640, 480, cx=0.2)], E, S, phase="guide").code == FrameCode.MULTI
    assert assess(img(), [], E, S, phase="guide").code == FrameCode.NO_FACE
    edge = face_det(640, 480, cx=0.5, cy=0.05)
    assert assess(img(), [edge], Q, S, phase="guide").code == FrameCode.EDGE

def test_dark_and_blur():
    dark = cv2.imdecode(np.frombuffer(noise_jpeg(mean=20), np.uint8), cv2.IMREAD_COLOR)
    assert assess(dark, [face_det(640, 480)], E, S, phase="guide").code == FrameCode.DARK
    flat = np.full((480, 640, 3), 128, np.uint8)
    assert assess(flat, [face_det(640, 480)], E, S, phase="guide").code == FrameCode.BLUR
```

`noise_jpeg(mean=20)` must give a mean brightness below 70. Clip the noise to `mean ± 20`.

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv run pytest tests/test_assess.py -q`
Expected: FAIL (`ModuleNotFoundError: app.pipeline.assess`).

- [ ] **Step 3: Implement `assess.py` and `tests/fakes.py`**

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest tests/test_assess.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/pipeline/assess.py tests/fakes.py tests/test_assess.py
git commit -m "feat(pipeline): per-frame assess with oval target and directional codes"
```

---

### Task 5: Pipeline seam, consistency check and REST batch evaluation

**Files:**
- Modify: `app/pipeline/service.py`, `app/pipeline/quality.py`
- Create: `app/pipeline/batch.py`
- Test: `tests/test_service.py` (rewrite), `tests/test_quality.py` (adapt), `tests/test_batch.py`

**Interfaces:**
- Consumes: `read_frame` (Task 2), `assess` (Task 4), `FakePipeline`/`face_det`/`noise_jpeg` (Task 4).
- Produces:
  - `FacePipeline.detect(img) -> list[Detection]`, run at `det_count_thresh`.
  - `FacePipeline.embed(aligned: list[np.ndarray]) -> list[tuple[np.ndarray, float]]`. Returns an L2-normalized float32 vector and the raw norm. A zero norm gives `(zeros, 0.0)`. One ONNX batch per call.
  - `process()` is removed.
  - `quality.consistency_filter(embs: list[np.ndarray], norms: list[float], min_cos: float) -> tuple[list[int], int]`. The anchor is the index of the highest norm. Returns the kept indices (cosine ≥ `min_cos`, in input order) and the number rejected.
  - `quality.consistency_failed(rejected: int, total: int) -> bool`: `rejected >= 2 or (rejected > 0 and 3 * rejected >= total)`.
  - `quality.combine(embs, norms, idxs, top_k) -> tuple[np.ndarray, float, list[int]]`. Takes the `top_k` highest norms among `idxs` and returns their normalized mean, the best norm, and the used indices.
  - `check_detections`, `aggregate` and `main_reject_reason` are removed when nothing uses them any more.
  - `batch.FrameOutcome(index, code: FrameCode, detail, det_score, norm, embedding)` with `.to_public() -> {"index", "accepted", "code", "message"}`, where `message` comes from `FRAME_MESSAGES`.
  - `batch.Collected(vector, norm, used: list[int], best_index: int)`.
  - `batch.UploadEval(frames: list[FrameOutcome], collected: Collected | None, main_reason: FrameCode | None, normalized: list[bytes | None])`. `normalized` holds the re-encoded normalized JPEG of each frame (quality 90), used for saving.
  - `batch.evaluate_upload(pipeline, images: list[bytes], mode: str, s: Settings) -> UploadEval`:
    - per image: `read_frame` with the upload limits and `long_side = collect_long_side`, then `assess(..., phase="collect", use_target=False)`;
    - embed every `OK` frame in one call; `norm < min_norm` → `LOW_QUALITY`;
    - then `consistency_filter`: a failure gives `collected = None` and `main_reason = MULTI`;
    - fewer than `s.min_good_frames` kept gives `collected = None` and `main_reason` = the most frequent non-OK code (ties go to the first seen; `NO_FACE` if there is none);
    - otherwise `combine(..., s.top_k_frames)`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_quality.py
def test_consistency_filter_and_failed():
    a, b = unit(0), normalize(unit(0) + 0.1 * unit(1))
    kept, rej = consistency_filter([a, b, unit(5)], [30, 25, 20], 0.5)
    assert kept == [0, 1] and rej == 1
    assert consistency_failed(1, 3) and consistency_failed(2, 9) and not consistency_failed(1, 4) and not consistency_failed(0, 3)

def test_combine_uses_top_norms():
    v, best, used = combine([unit(0), unit(1), unit(2)], [10, 30, 20], [0, 1, 2], 2)
    assert used == [1, 2] and best == 30 and np.isclose(np.linalg.norm(v), 1)

# tests/test_batch.py
def test_upload_success_and_failure_reasons():
    p = FakePipeline()
    r = evaluate_upload(p, [noise_jpeg()] * 3, "enroll", Settings())
    assert r.collected is not None and [f.code for f in r.frames] == [FrameCode.OK] * 3 and p.embed_calls == 1
    p.dets = lambda img: []
    r = evaluate_upload(p, [noise_jpeg()] * 3, "enroll", Settings())
    assert r.collected is None and r.main_reason == FrameCode.NO_FACE

def test_upload_off_center_face_accepted():
    p = FakePipeline(); p.dets = lambda img: [face_det(img.shape[1], img.shape[0], cx=0.2, width=150)]
    assert evaluate_upload(p, [noise_jpeg()] * 2, "enroll", Settings()).collected is not None

def test_upload_consistency_failure_is_multi():
    p = FakePipeline(); p.vectors = [(unit(0), 30.0), (unit(1), 29.0), (unit(2), 28.0)]
    r = evaluate_upload(p, [noise_jpeg()] * 3, "search", Settings())
    assert r.collected is None and r.main_reason == FrameCode.MULTI

def test_upload_accepts_phone_sized_photo():
    p = FakePipeline()
    assert evaluate_upload(p, [noise_jpeg(4000, 3000)] * 2, "search", Settings()).frames[0].code == FrameCode.OK
```

In `tests/test_service.py`, keep the `models`-marked real-model test and adapt it: on `tests/assets/t1.jpg`, `detect` returns ≥ 1 face, and `embed([align_face(...)])` returns a norm > 0 with a unit vector. Replace the `process()` tests with `detect` and `embed` shape tests that use `FacePipeline.from_parts` with the existing fake detector and embedder.

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv run pytest tests/test_quality.py tests/test_batch.py tests/test_service.py -q`
Expected: FAIL (`ImportError`).

- [ ] **Step 3: Implement the changes in `service.py`, `quality.py` and `batch.py`**

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest tests/test_quality.py tests/test_batch.py tests/test_service.py -q`
Expected: PASS. Run the real-model test too if the models exist: `uv run pytest -m models -q`.

- [ ] **Step 5: Commit**

```bash
git add app/pipeline tests/test_quality.py tests/test_batch.py tests/test_service.py
git commit -m "feat(pipeline): detect/embed seam, consistency check, REST batch evaluation"
```

---

### Task 6: `StreamSession` state machine (spec §5.2)

**Files:**
- Create: `app/stream/__init__.py`, `app/stream/session.py`
- Test: `tests/test_session.py`

**Interfaces:**
- Consumes: `StreamProfile`, `Settings` (Task 1), `FrameCode`/`FRAME_MESSAGES` (Task 2), `consistency_filter`/`consistency_failed` (Task 5).
- Produces:
  - `@dataclass FrameEval(code: FrameCode, box: list[float] | None, detail: str | None = None, embedding: np.ndarray | None = None, norm: float | None = None, image: bytes | None = None)`.

    The caller sets `code = LOW_QUALITY` when `norm < min_norm` before passing it in. `image` is the normalized JPEG, kept for saving.
  - `class StreamSession(mode, prof, s, *, hints: bool, now_ms: float)`, with:
    - `.phase: Literal["wait", "collect"]`;
    - `.ready() -> dict`: `{"type": "ready", "mode": mode}`, plus `target` (as a dict) for enroll, plus `resolution` (guide hint) when `hints`;
    - `.on_frame(now_ms, ev: FrameEval) -> list[dict]`: the messages to send, always starting with exactly one `guide`;
    - `.done: list[FrameEval] | None`: the kept frames once MATCH is reached;
    - `.main_reason() -> FrameCode`: the most frequent non-OK code over the whole connection (ties go to the first seen; `NO_FACE` if there is none).
  - `guide` message: `{"type": "guide", "state": phase, "code", "message", "box"?, "progress"?, "detail"?}`.
    - `box` is present when `ev.box` is set.
    - `progress` is present in collect: `min(1, kept / min_frames)`, rounded to 2 decimals.
    - `state` is the phase **after** handling the frame.

  Rules:
  - **WAIT:**
    - `OK` starts or continues an OK run; any other code resets it.
    - When the run has lasted ≥ `settle_ms`, switch to COLLECT, add this frame as the first collected one, and emit `[guide, {"type": "collect", "resolution"?: collect hint}]`.
  - **COLLECT:**
    - An `OK` frame whose box has IoU < `s.iou_min` with the last kept box becomes a non-OK `MULTI` with detail `"face jumped (IoU 0.xx < 0.30)"`.
    - `OK` frames are kept, and the lost timer is cleared.
    - `MULTI` from detection, or a non-OK run longer than `lose_ms` → abort.
    - After a kept frame, once `kept ≥ min_frames` and `now − collect_start ≥ collect_ms`, run consistency:
      - a failure aborts with code `MULTI`;
      - if the kept count is still ≥ `min_frames`, set `done` (no more messages; the caller emits `processing`);
      - otherwise drop the outliers and keep collecting.
    - `now − collect_start > collect_max_ms` without `done` → abort.
  - **Abort:** clear the collected frames, set the phase to WAIT, emit `guide` (state `"wait"`, code = the cause), plus `{"type": "resolution", "resolution": guide hint}` when `hints`.

- [ ] **Step 1: Write failing tests**, with a helper `run(session, [(t_ms, FrameEval), ...]) -> list[dict]`

```python
OKF = lambda: FrameEval(FrameCode.OK, [0.4, 0.3, 0.6, 0.6], embedding=unit(0), norm=30.0, image=b"j")
BAD = lambda c=FrameCode.POSE: FrameEval(c, [0.4, 0.3, 0.6, 0.6])
P = replace(Settings().profile("search"))   # settle 300, collect 1000, max 2500, lose 300, min 3

def test_settle_then_collect_then_done():
    s = StreamSession("search", P, Settings(), hints=False, now_ms=0)
    msgs = run(s, [(0, OKF()), (200, OKF()), (300, OKF())])
    assert [m["type"] for m in msgs[-2:]] == ["guide", "collect"] and "resolution" not in msgs[-1]
    run(s, [(600, OKF()), (900, OKF()), (1300, OKF())])
    assert s.done is not None and len(s.done) >= 3

def test_settle_resets_on_bad_frame():
    s = StreamSession("search", P, Settings(), hints=False, now_ms=0)
    run(s, [(0, OKF()), (200, BAD()), (400, OKF()), (650, OKF())])
    assert s.phase == "wait"

def test_short_loss_tolerated_long_loss_aborts():
    s = collecting_session()                      # helper: reaches COLLECT at t=300
    run(s, [(400, BAD()), (500, OKF())]); assert s.phase == "collect"
    msgs = run(s, [(600, BAD(FrameCode.DARK)), (950, BAD(FrameCode.DARK))])
    assert s.phase == "wait" and msgs[-1]["code"] == "DARK"

def test_multi_aborts_immediately_and_hints_resolution():
    s = collecting_session(hints=True)
    msgs = run(s, [(400, BAD(FrameCode.MULTI))])
    assert s.phase == "wait" and msgs[-1] == {"type": "resolution", "resolution": {"long_side": 320, "quality": 0.6}}

def test_iou_jump_counts_as_multi():
    s = collecting_session()
    far = FrameEval(FrameCode.OK, [0.0, 0.0, 0.1, 0.1], embedding=unit(0), norm=30.0)
    msgs = run(s, [(400, far)])
    assert msgs[0]["code"] == "MULTI" and msgs[0]["detail"].startswith("face jumped")

def test_collect_max_aborts_and_consistency_aborts():
    s = collecting_session()
    run(s, [(2900, OKF())]); assert s.phase == "wait"
    s = collecting_session()
    odd = lambda i: FrameEval(FrameCode.OK, [0.4, 0.3, 0.6, 0.6], embedding=unit(i), norm=30.0 - i)
    msgs = run(s, [(600, odd(1)), (900, odd(2)), (1300, odd(3))])
    assert s.phase == "wait" and msgs[-1]["code"] == "MULTI"

def test_ready_payloads():
    e = StreamSession("enroll", Settings().profile("enroll"), Settings(), hints=True, now_ms=0).ready()
    assert e["target"] == {"cx": 0.5, "cy": 0.45, "w": 0.45, "aspect": 1.3} and e["resolution"]["long_side"] == 320
    assert StreamSession("search", P, Settings(), hints=False, now_ms=0).ready() == {"type": "ready", "mode": "search"}

def test_main_reason_most_frequent():
    s = StreamSession("search", P, Settings(), hints=False, now_ms=0)
    run(s, [(0, BAD(FrameCode.DARK)), (100, BAD(FrameCode.POSE)), (200, BAD(FrameCode.DARK))])
    assert s.main_reason() == FrameCode.DARK
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv run pytest tests/test_session.py -q`
Expected: FAIL (`ModuleNotFoundError: app.stream`).

- [ ] **Step 3: Implement `session.py`**

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest tests/test_session.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/stream tests/test_session.py
git commit -m "feat(stream): WAIT/COLLECT state machine with consistency and IoU checks"
```

---

### Task 7: `FaceService`, auth, and the REST routes `/faces*`

**Files:**
- Create: `app/faces.py`, `app/auth.py`, `app/params.py`
- Modify: `app/api.py`, `app/pipeline/types.py` (`RejectCode` changes), `static/js/stats.js` (labels for the new reasons)
- Test: `tests/test_api.py` (rewrite its helpers; keep the attempts and stats tests), `tests/test_auth.py`, `tests/test_params.py`

**Interfaces:**
- Consumes: `evaluate_upload`, `Collected` (Task 5), `Repo`, `score_all`.
- Produces:
  - `RejectCode` changes: add `FACE_EXISTS, UNAUTHORIZED, INVALID_REQUEST, TIMEOUT, IDLE, TOO_MANY_CONNECTIONS, FRAME_TOO_LARGE`, with the messages in Global Constraints. Remove `USER_ID_TAKEN`, `INVALID_USER_ID`, `INVALID_NAME`, `MULTIPLE_FACES`, `FACE_TOO_SMALL`.
  - `app/params.py`, the lenient readers shared by REST and WS (Task 8):
    - `read_mode(v: str | None) -> Literal["enroll", "search"] | None`: `None`/empty → `None` (missing);
    - `read_bool(v) -> bool`;
    - `read_top_k(v) -> int`;
    - `read_name(v, user_id) -> str`;
    - `present(v) -> bool`: not `None` and not an empty/whitespace string;
    - `missing(field: str) -> JSONResponse`: 422 with `{code: "INVALID_REQUEST", message, detail: "missing <field>"}`.
  - The FastAPI `RequestValidationError` handler keeps returning 422 `INVALID_REQUEST`. Routes declare every form field as optional and check presence themselves, so FastAPI never rejects a request on a value.
  - `auth.principal(s: Settings, key: str | None, origin: str | None, host: str | None) -> str | None`.
    - A valid key gives `"key:" + sha256(key)[:8]`.
    - Demo access gives `"demo"`.
    - Otherwise `None`. Compare keys with `hmac.compare_digest`.
  - `auth.require_key`: a FastAPI dependency for HTTP routes. It raises a 401 JSON `{code: "UNAUTHORIZED", message}`.
  - `class FaceService(s, repo, images_root)`:
    - `enroll_conflict(user_id, overwrite) -> RejectCode | None`: `FACE_EXISTS` when the user has a current template and `overwrite` is false.
    - `enroll(user_id, name, overwrite, c: Collected, saves: list[tuple[bytes, bool, str | None, float | None, float | None]]) -> dict`.
      - Re-checks the conflict inside the call and raises `FaceExists` if there is one.
      - Creates the user if missing, with `name or user_id`. The name is ignored for an existing user.
      - Saves the template and every `saves` entry: `(jpeg, accepted, reason, norm, det_score)` under `enroll/{sha256(user_id)[:16]}/{batch}_{i}.jpg` via `add_enroll_frame`.
      - Returns the §6 enroll result without `type`.
    - `search(c: Collected, best_jpeg: bytes, top_k: int, user_ids: list[str] | None) -> dict`.
      - Scores against all current templates and logs an unlabeled `scored` attempt with **all** scores. It also stores the template snapshot and image, exactly as `/api/identify` did.
      - `results` are filtered to `user_ids` when given, then cut to `top_k`.
      - `matched` is the top filtered entry if its score ≥ `threshold`.
      - Returns the §6 search result with `search_id` = attempt id.
    - `log_rejected_search(main_reason: FrameCode, norm: float | None, best_jpeg: bytes | None) -> int`.
    - `list_faces() -> list[dict]`: users with a current template, as `{user_id, name, created_at, template_id}`.
    - `delete(user_id) -> bool`.
  - REST routes, all behind `require_key`:
    - `POST /faces`, form fields `user_id` (required), `name?`, `overwrite?`, `images[]` (required, ≥ 1 file), read with `app/params.py`:
      - `200` enroll result;
      - `409 FACE_EXISTS`;
      - `422 INVALID_REQUEST` (missing field), `TOO_MANY_IMAGES` or `NOT_ENOUGH_GOOD_FRAMES`. The last one has body `{status: "failed", code, main_reason, message, frames}`, with `message = "Không đủ ảnh tốt, vui lòng quét lại (<main_reason message>)"`.
      - Enroll saves every uploaded frame (`accepted` = `OK`) — same as before.
    - `POST /faces/search`, form fields `top_k?` (lenient), `user_ids[]?`, `images[]` (required): `200` search result, or `422` as above. A failure logs a rejected attempt.
    - `GET /faces`: `list_faces()`.
    - `DELETE /faces/{user_id:path}`: `204`, or `404 USER_NOT_FOUND`. The `:path` converter lets ids containing `/` through.
  - Also behind `require_key`: `/api/attempts*`, `/api/stats`, `/api/images/…`. Not behind it: `/api/health` and static files.
  - Remove: `/api/users*` and `/api/identify`.
  - `create_app(settings, pipeline=None, repo=None)` keeps its signature and stores `app.state.faces = FaceService(...)`.

- [ ] **Step 1: Write failing tests**

  Rewrite the `tests/test_api.py` fixtures:
  - `settings` uses `api_keys=["k"]`;
  - `client` sends `headers={"x-api-key": "k"}` by default;
  - the pipeline is `tests.fakes.FakePipeline`;
  - `enrolled(client, fake, uid, vec)` posts 3 `noise_jpeg()` to `/faces` after queueing `vec` three times;
  - `identify(client, fake, vec)` posts to `/faces/search` and returns `search_id`;
  - a rejected search uses `fake.dets = lambda img: []`.

  Keep every existing attempts, labeling and stats test working through these helpers. New tests:

```python
def test_auth_required_except_health(client):
    assert client.get("/api/health", headers={}).status_code == 200
    for m, u in [("get", "/faces"), ("get", "/api/stats"), ("get", "/api/attempts")]:
        r = getattr(client, m)(u, headers={"x-api-key": "wrong"})
        assert r.status_code == 401 and r.json()["code"] == "UNAUTHORIZED"

def test_demo_mode_same_origin_only(tmp_path):
    c = make_client(tmp_path, api_keys=[], demo_mode=True)
    assert c.get("/faces").status_code == 200
    assert c.get("/faces", headers={"origin": "http://evil.example"}).status_code == 401
    assert make_client(tmp_path, api_keys=[], demo_mode=False).get("/faces").status_code == 401

def test_enroll_create_and_face_exists(client, fake):
    r = enroll_req(client, "u1", name="An")          # helper: POST /faces with 3 noise_jpeg()
    j = r.json()
    assert r.status_code == 200 and set(j) == {"mode", "status", "user_id", "name", "created", "template_id", "quality"}
    assert (j["status"], j["user_id"], j["name"], j["created"]) == ("enrolled", "u1", "An", True)
    assert enroll_req(client, "u1").status_code == 409 and enroll_req(client, "u1").json()["code"] == "FACE_EXISTS"
    r = enroll_req(client, "u1", overwrite="true", name="ignored")
    assert r.json()["created"] is False and r.json()["name"] == "An"

def test_search_filters_and_logs_all_scores(client, fake):
    enrolled(client, fake, "a", unit(0)); enrolled(client, fake, "b", unit(1))
    fake.vectors = [(unit(1), 30.0)] * 3
    r = client.post("/faces/search", data={"user_ids": ["a", "ghost"], "top_k": "5"}, files=jpegs(3)).json()
    assert r["status"] == "no_match" and r["matched"] is None and [e["user_id"] for e in r["results"]] == ["a"]
    att = next(a for a in client.get("/api/attempts").json() if a["id"] == r["search_id"])
    assert {e["user_id"] for e in att["top5"]} == {"a", "b"}

def test_search_matched_shape(client, fake):
    enrolled(client, fake, "a", unit(0))
    fake.vectors = [(unit(0), 30.0)] * 3
    r = client.post("/faces/search", files=jpegs(3)).json()
    assert r["status"] == "matched" and r["matched"]["user_id"] == "a" and r["threshold"] == 0.4
    assert set(r) == {"mode", "search_id", "status", "matched", "threshold", "results", "quality"}

def test_search_rejected_logs_fta(client, fake):
    fake.dets = lambda img: []
    r = client.post("/faces/search", files=jpegs(3))
    assert r.status_code == 422 and r.json()["main_reason"] == "NO_FACE"
    assert client.get("/api/stats").json()["fta_by_reason"] == {"NO_FACE": 1}

def test_list_delete_and_old_routes_gone(client, fake):
    enrolled(client, fake, "a", unit(0))
    assert [f["user_id"] for f in client.get("/faces").json()] == ["a"]
    assert client.delete("/faces/a").status_code == 204 and client.delete("/faces/a").status_code == 404
    assert client.post("/api/identify").status_code in (404, 405)
    assert client.get("/api/users").status_code in (404, 405)

def test_missing_fields_only(client):
    r = client.post("/faces", files=jpegs(3))
    assert r.status_code == 422 and r.json()["code"] == "INVALID_REQUEST" and r.json()["detail"] == "missing user_id"
    assert client.post("/faces", data={"user_id": "  "}, files=jpegs(3)).json()["detail"] == "missing user_id"
    assert client.post("/faces", data={"user_id": "u"}).json()["detail"] == "missing images"
    assert client.post("/faces/search").json()["detail"] == "missing images"
    assert client.post("/faces", data={"user_id": "u"}, files=jpegs(9)).json()["code"] == "TOO_MANY_IMAGES"

def test_values_are_lenient_and_extras_ignored(client, fake):
    r = enroll_req(client, "u2", overwrite="maybe", extra={"foo": "bar", "top_k": "x"})
    assert r.status_code == 200                                   # overwrite=maybe → false; foo/top_k ignored
    r = client.post("/faces/search", data={"top_k": "abc", "mode": "x"}, files=jpegs(3))
    assert r.status_code == 200 and len(r.json()["results"]) <= 5

@pytest.mark.parametrize("uid", ["a b", "../../etc", "x/y", "Nguyễn Văn A", "9" * 200])
def test_odd_user_ids_round_trip_and_stay_inside_images_root(client, fake, settings, uid):
    assert enroll_req(client, uid).status_code == 200
    assert uid in [f["user_id"] for f in client.get("/faces").json()]
    root = (settings.data_dir / "images").resolve()
    assert all(p.resolve().is_relative_to(root) for p in root.rglob("*"))
    assert client.delete(f"/faces/{quote(uid, safe='')}").status_code == 204
    assert uid not in [f["user_id"] for f in client.get("/faces").json()]
```

  `enroll_req(client, uid, name=None, overwrite=None, extra=None)` posts 3 `noise_jpeg()` with those form fields. Add `tests/test_params.py` for the lenient readers: `read_mode("Enroll") == "enroll"`, `read_mode("serach") == "search"`, `read_mode("") is None`, `read_top_k("abc") == 5`, `read_top_k("50") == 20`, `read_top_k("0") == 1`, `read_bool("YES") is True`, `read_bool("maybe") is False`, `read_name("  ", "u") == "u"`, `len(read_name("x" * 300, "u")) == 100`.

  In `tests/test_auth.py`, unit-test `principal()`: a valid key, an invalid key, demo with no origin, demo with the same origin, demo with a cross origin, and demo when `demo_mode` is off.

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv run pytest tests/test_api.py tests/test_auth.py tests/test_params.py -q`
Expected: FAIL (404 on `/faces`, `ModuleNotFoundError: app.auth`).

- [ ] **Step 3: Implement `auth.py`, `faces.py` and the `api.py` routes**

  In `stats.js`, add `REASON` labels for the new codes `MULTI`, `FAR`, `EDGE`, `POSE`, `DARK`, `BRIGHT`, `BLUR`, `NEAR`, `MOVE_*` and `FRAME_TOO_LARGE`, using the spec messages. Keep the old labels so historical attempts still render.

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest -q`
Expected: the whole Python suite PASSES.

- [ ] **Step 5: Commit**

```bash
git add app tests static/js/stats.js
git commit -m "feat(api): /faces REST endpoints, x-api-key auth, FaceService; drop /api/users and /api/identify"
```

---

### Task 8: WebSocket endpoint `/faces/stream`

**Files:**
- Create: `app/stream/ws.py`
- Modify: `app/api.py` (register the route)
- Test: `tests/test_ws.py`

**Interfaces:**
- Consumes: `principal`, `app/params.py` readers (Task 7), `FaceService` (Task 7), `StreamSession`/`FrameEval` (Task 6), `read_frame` (Task 2), `assess` (Task 4), `pipeline.detect`/`embed` (Task 5).
- Produces: `register_stream(app, s, pipeline, faces: FaceService) -> None`, which adds `WS /faces/stream`. Behaviour:
  1. **Handshake checks, before `accept()`.** On failure, call `ws.send_denial_response(JSONResponse({code, message, detail?}, status))` and return. No socket is opened. In order:
     - `principal(s, headers.get("x-api-key"), headers.get("origin"), headers.get("host"))` is `None` → `401 UNAUTHORIZED`;
     - the per-principal counter in `app.state.ws_slots` ≥ `max_connections_per_key` → `429 TOO_MANY_CONNECTIONS`;
     - read the query with `app/params.py`: `mode` missing → `422 INVALID_REQUEST`, detail `"missing mode"`; enroll without `user_id` → `"missing user_id"`. `name`, `overwrite`, `top_k`, `user_ids` (repeated) and `hints` are read leniently;
     - `faces.enroll_conflict(user_id, overwrite)` → `409 FACE_EXISTS`.
  2. **Take a slot, then `accept()`.** The slot is released in `finally`, on every exit path.
  3. **Ready.** Send `session.ready()`.
  4. **Frame loop.**
     - A reader task keeps only the **latest** binary frame in a one-slot buffer. Text messages are ignored.
     - The processor waits up to `stream_idle_s` for a frame (`IDLE`, close `4408` on expiry), and checks the deadline `stream_timeout_s` from accept. On expiry it sends `error TIMEOUT` with `main_reason` and closes `4408`; in search mode it also calls `faces.log_rejected_search(...)`.
     - Per frame, in the threadpool:
       - `read_frame` with the WS limits. A `FrameError` → `guide` with that code; after `max_bad_frames` in a row → `error` with that code, close `4400`.
       - `detect`, then `assess(phase=session.phase)`.
       - In collect, when the code is `OK`: `embed`. `norm < min_norm` → `LOW_QUALITY`.
       - The aspect `detail` from `read_frame` is copied to the `guide` when `assess` has no detail of its own.
       - `session.on_frame` → send its messages.
  5. **Done.** Send `{"type": "processing"}`, then run the business step in the threadpool:
     - `Collected` via `combine(...)` over `session.done`;
     - `faces.enroll(...)` (saves the used frames, `accepted = True`) or `faces.search(...)` (with the best frame's JPEG);
     - send `{"type": "result", **result}` and close `1000`.
     - A `FaceExists` raised from `enroll` → `error FACE_EXISTS`, close `4409`.
  6. **Client disconnect.** At any point it ends quietly: no log, and the slot is released.

- [ ] **Step 1: Write failing tests**

  Use `TestClient.websocket_connect`. The settings make settle and collect instant: both profiles get `settle_ms=0`, `collect_ms=0`, `min_frames=3`. Use `FakePipeline`.

```python
def connect(c, q="mode=search", key="k"):
    return c.websocket_connect(f"/faces/stream?{q}", headers={"x-api-key": key} if key else {})

def drive(ws, frame=noise_jpeg, limit=50) -> list[dict]:
    """Send a frame after each guide; collect every message until result/error."""
    out = []
    for _ in range(limit):
        ws.send_bytes(frame())
        while True:
            m = ws.receive_json(); out.append(m)
            if m["type"] in ("result", "error"): return out
            if m["type"] == "guide": break
    raise AssertionError("no result")

def test_search_happy_path_message_order(client, fake):
    enrolled(client, fake, "a", unit(0)); fake.vectors = [(unit(0), 30.0)] * 10
    with connect(client) as ws:
        assert ws.receive_json() == {"type": "ready", "mode": "search"}
        types = [m["type"] for m in drive(ws)]
    assert types.index("collect") < types.index("processing") < types.index("result") == len(types) - 1

def test_enroll_ready_has_target_and_hints_opt_in(client):
    with connect(client, "mode=enroll&user_id=u1&hints=true") as ws:
        m = ws.receive_json()
        assert m["target"]["cy"] == 0.45 and m["resolution"] == {"long_side": 320, "quality": 0.6}

def denied(c, q, key="k") -> WebSocketDenialResponse:
    with pytest.raises(WebSocketDenialResponse) as e:
        with connect(c, q, key): pass
    return e.value

def test_handshake_rejections_are_http(client, fake):
    r = denied(client, "mode=search", key="bad")
    assert r.status_code == 401 and r.json()["code"] == "UNAUTHORIZED"
    r = denied(client, "top_k=5")
    assert r.status_code == 422 and r.json()["detail"] == "missing mode"
    r = denied(client, "mode=enroll")
    assert r.status_code == 422 and r.json()["detail"] == "missing user_id"
    enrolled(client, fake, "a", unit(0))
    r = denied(client, "mode=enroll&user_id=a")
    assert r.status_code == 409 and r.json()["code"] == "FACE_EXISTS"

def test_lenient_query_values_connect(client):
    for q in ["mode=serach&top_k=abc&foo=1", "mode=enroll&user_id=a b&overwrite=maybe&hints=nope"]:
        with connect(client, q) as ws:
            assert ws.receive_json()["type"] == "ready"

def test_connection_limit_is_http_429(client_limit_1):        # max_connections_per_key=1
    with connect(client_limit_1) as ws:
        ws.receive_json()
        assert denied(client_limit_1, "mode=search").status_code == 429

def test_too_large_frames_close_after_five(client):
    with connect(client) as ws:
        ws.receive_json()
        for _ in range(5):
            ws.send_bytes(b"\xff\xd8" + b"0" * 300_001); m = ws.receive_json()
        assert m["type"] == "error" and m["code"] == "FRAME_TOO_LARGE"

def test_connection_slots_released_on_disconnect(client, app):
    for _ in range(25):                           # limit is 20: leaking slots would give a 429 here
        with connect(client) as ws:
            ws.receive_json()
    assert all(v == 0 for v in app.state.ws_slots.values())

def test_idle_and_timeout(client_fast_timeouts, fake):   # stream_idle_s=0.2, stream_timeout_s=0.5
    with connect(client_fast_timeouts) as ws:
        ws.receive_json(); m = ws.receive_json()
        assert m["code"] == "IDLE"
    fake.dets = lambda img: []
    with connect(client_fast_timeouts) as ws:
        ws.receive_json()
        m = {}
        while m.get("type") != "error":
            ws.send_bytes(noise_jpeg()); m = ws.receive_json()
        assert m["code"] == "TIMEOUT" and m["main_reason"] == "NO_FACE"
```

Also assert, in the happy-path test, that the `result` message's keys match spec §6 (the search shape from Task 7 plus `"type"`).

- [ ] **Step 2: Run the tests and see them fail**

Run: `uv run pytest tests/test_ws.py -q`
Expected: FAIL (the WS route is not found; `WebSocketDisconnect` or `WebSocketDenialResponse` 404 on connect).

- [ ] **Step 3: Implement `ws.py` and register it in `create_app`**

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest -q`
Expected: the whole Python suite PASSES.

- [ ] **Step 5: Commit**

```bash
git add app/stream/ws.py app/api.py tests/test_ws.py
git commit -m "feat(stream): WS /faces/stream with auth, limits, latest-frame policy"
```

---

### Task 9: Calibrate the SCRFD-based thresholds on real data

**Files:**
- Create: `scripts/calibrate_stream.py`
- Modify: `config.toml` (calibrated values, each with a comment naming its source)

**Interfaces:**
- Consumes: the real `FacePipeline` (Task 5), `read_frame`, `estimate_pose`, `brightness`, `sharpness`, `align_face`.
- Produces:
  - `uv run python scripts/calibrate_stream.py [--data data/images]`.
  - Over two sets, `enroll/**.jpg` and `attempts/*.jpg`, it prints a table with p1, p5, p50, p95 and p99 of: yaw, pitch (raw, without offset), roll, brightness, sharpness, and (for the enroll set) `ratio = mirrored box width / (target.w × W)`, `dx` and `dy` against the configured `target`.
  - It counts how many enroll frames pass the current enroll gate.
  - Images with no single face are counted and skipped.

  Context: the enroll images were captured only when the old MediaPipe oval check said OK. That makes their distribution the reference for what "inside the oval" looks like in SCRFD terms.

- [ ] **Step 1: Write the script.** It is read-only and must not touch the DB.

- [ ] **Step 2: Run it**

Run: `uv run python scripts/calibrate_stream.py`
Expected: two tables (about 20 enroll and about 73 attempt images) with no traceback.

- [ ] **Step 3: Update `config.toml` from the printed numbers by these rules**

  | Key | Rule |
  |---|---|
  | `pitch_offset` | enroll median pitch, rounded to 0.5° |
  | `[stream.enroll] min_ratio` / `max_ratio` | enroll min/max ratio widened by 0.05 and rounded to 0.05 |
  | `max_offset` | `max(0.08, max(|dx|, |dy|) + 0.02)`, rounded to 0.01 |
  | `min_sharpness` (enroll) | enroll p5 floored to a multiple of 5 |
  | `min_sharpness` (search) | half the enroll value |

  Brightness bounds stay as in the spec unless enroll p1 or p99 falls outside them. In that case, keep the spec values and record a ruling. Put every changed value and its source percentile in the ledger.

- [ ] **Step 4: Re-run the script and the suite**

Run: `uv run python scripts/calibrate_stream.py && uv run pytest -q`
Expected:
- With the new config, ≥ 90% of enroll frames pass the enroll gate (the script prints `enroll gate pass: N/M`).
- The suite PASSES. Tests use `Settings()` defaults, not `config.toml`, except `test_repo_config_loads`.

- [ ] **Step 5: Commit**

```bash
git add scripts/calibrate_stream.py config.toml
git commit -m "chore: calibrate SCRFD-based pose/oval/sharpness thresholds on collected data"
```

---

### Task 10: Demo pages as WS clients, removing MediaPipe, docs

**Files:**
- Create: `static/js/facestream.js`, `tests_js/facestream.test.mjs`, `scripts/smoke_stream.py`
- Modify: `static/enroll.html`, `static/js/enroll.js`, `static/identify.html`, `static/js/identify.js`, `static/js/api.js`, `scripts/fetch_vendor.sh`, `README.md`
- Delete: `static/js/capture.js`, `static/js/guidance.js`, `static/js/session.js`, `tests_js/guidance.test.mjs`, `tests_js/session.test.mjs`

**Interfaces:**
- Consumes: `WS /faces/stream`, `GET /faces`, `DELETE /faces/{user_id}`, `/api/health` (Tasks 7–8).
- Produces, in `facestream.js`:
  - `frameSize(vw, vh, longSide) -> {w, h}`: downscale only, aspect preserved.
  - `mirrorBox([x1, y1, x2, y2]) -> [1 − x2, y1, 1 − x1, y2]`.
  - `ovalGeometry(target, W, H) -> {cx, cy, rx, ry}`, with `ry = rx·aspect`.
  - `openStream({video, overlay, hintEl, query, onResult, onError}) -> {close()}`:
    - follows the spec §9.1 sample, connecting directly to `ws(s)://<same host>/faces/stream?<query>&hints=true` (the demo relies on `demo_mode`);
    - draws the oval from `ready.target` (enroll), or the mirrored `box` (search, green when `OK`, red otherwise);
    - shows `message` in `hintEl`.
- Pages:
  - **`enroll.html`:** a form with `user_id` (required, no pattern), an optional `name` and an `overwrite` checkbox. "Bắt đầu" opens `mode=enroll`. The users table comes from `GET /faces`, with a delete button calling `DELETE /faces/{id}`.
  - **`identify.html`:** "Bắt đầu" opens `mode=search&top_k=5`. On `result`, render `results` with the existing `verdict()` and threshold slider. "Quét lại" opens a new connection.
  - **`api.js`:** drop `createUser`, `enroll`, `identify`; add `getFaces()` and `deleteFace(id)`. HTTP calls send no key and rely on `demo_mode`.
- `fetch_vendor.sh`: download only Chart.js.
- `README.md`:
  - replace the API section with `/faces*` and `WS /faces/stream` (point to the spec for the details);
  - document `api_keys` / `FACE_API_KEYS` and `demo_mode = true` for local demos;
  - remove the MediaPipe mentions;
  - update the test commands.

- [ ] **Step 1: Write failing JS tests**

```js
import { frameSize, mirrorBox, ovalGeometry } from "../static/js/facestream.js";
test("frameSize keeps aspect, never upscales", () => {
  assert.deepEqual(frameSize(1280, 720, 640), { w: 640, h: 360 });
  assert.deepEqual(frameSize(480, 640, 320), { w: 240, h: 320 });
  assert.deepEqual(frameSize(320, 240, 640), { w: 320, h: 240 });
});
test("mirrorBox", () => assert.deepEqual(mirrorBox([0.1, 0.2, 0.3, 0.4]), [0.7, 0.2, 0.9, 0.4]));
test("ovalGeometry uses pixel aspect", () => {
  assert.deepEqual(ovalGeometry({ cx: 0.5, cy: 0.45, w: 0.45, aspect: 1.3 }, 480, 640),
                   { cx: 240, cy: 288, rx: 108, ry: 140.4 });
});
```

`mirrorBox` results must be compared after rounding to 6 decimals. Use a small `round6` helper in the test.

- [ ] **Step 2: Run the tests and see them fail**

Run: `node --test tests_js/facestream.test.mjs`
Expected: FAIL (`Cannot find module`).

- [ ] **Step 3: Implement `facestream.js`, rewrite the pages, remove the MediaPipe files, update `api.js`, `fetch_vendor.sh` and `README.md`**

  Check that nothing still imports the deleted modules: `grep -rn "capture.js\|guidance.js\|session.js\|tasks-vision" static scripts README.md` must print nothing.

- [ ] **Step 4: Run the JS tests and the Python suite**

Run: `node --test tests_js/*.test.mjs && uv run pytest -q`
Expected: all PASS.

- [ ] **Step 5: Headless smoke test with a fake camera** (`scripts/smoke_stream.py`)

  The script:
  1. Builds a y4m from `tests/assets/t1.jpg` with ffmpeg, scaled and padded to 640×480 with the face centred.
  2. Starts `uvicorn` on port 8099 with a scratch `data_dir` and `demo_mode = true`, using a temp config. It stores the PID in a file and stops the server with `pkill -P $PID; kill $PID`, never `ps | grep`.
  3. Runs Playwright Chromium with `--use-fake-device-for-media-stream --use-file-for-fake-video-capture=<y4m>`.
  4. Enrolls `smoke1` on `enroll.html`, then identifies on `identify.html`.

Run: `uv run --no-project --with playwright python scripts/smoke_stream.py`
Expected: prints `enroll: enrolled`, `search: matched smoke1`, and `js errors: 0`.

  If the asset face does not fit the calibrated oval, enroll will keep showing `MOVE_*`/`FAR`. In that case, adjust the pad/scale in the script, not the thresholds, and record it in the ledger.

- [ ] **Step 6: Commit**

```bash
git add -A static tests_js scripts README.md
git commit -m "feat(demo): WS-based enroll/identify pages; remove MediaPipe client"
```
