# Design: face capture and guidance running entirely on the server

Date: 2026-12-10 · Updated: 2026-12-11 (server-side frame sizing; oval target; handshake-time rejection; presence-only field checks; translated to English) · Status: proposed, not implemented

## 1. Goals

- The FE only does "camera + screen" work: it opens the camera, sends a stream of images, and shows the guidance text and the result. It runs no MediaPipe or any other model, and it does not pick frames.
- Every decision lives in the face service:
  - which images are good enough;
  - when to start collecting;
  - which images go into the model;
  - the enroll / search outcome.
- The face service is not exposed to browsers. Only the integrating party's BE calls it, authenticated with a Bearer API key, like the other AI services (for example voiceprint).
- The API has the same style as voiceprint:
  - `POST /faces` to enroll;
  - `POST /faces/search` to search;
  - plus a stream endpoint `WS /faces/stream`.

**Out of scope:**
- Liveness / anti-spoofing.
- Receiving images by URL (`image_urls`).
- WebRTC.
- Rate limiting per end user. The integrating BE handles that.

## 2. Architecture

```
Browser (FE)                Integrating BE                      Face service
┌──────────────────┐        ┌──────────────────────────┐        ┌──────────────────────────────┐
│ camera → canvas  │  WS    │ authenticate user (own    │  WS    │ per frame: SCRFD → checks →   │
│ send JPEG ──────────────► │ auth) · choose params     │ ─────► │ align → AdaFace (norm)        │
│ show guide/result ◄────── │ (mode, user_id…) +        │ ◄───── │ state machine WAIT/COLLECT/   │
└──────────────────┘        │ Bearer key · read result  │        │ MATCH → enroll / search       │
                            │ for its business logic    │        │ store template, log attempt   │
                            └──────────────────────────┘        └──────────────────────────────┘
```

- **WebSocket rather than WebRTC:**
  - A BE can proxy a WebSocket easily; WebRTC goes over UDP peer-to-peer and needs TURN/SFU.
  - The server receives plain JPEGs and controls the resolution. A video encoder would lower quality on its own when the network is weak.
  - Each scan lasts a few seconds, so WebRTC's bandwidth advantage is negligible.
- **No sessions or tokens:**
  - The browser never touches the service.
  - The BE opens the WebSocket to the service with an `Authorization: Bearer` header. The result flows through the BE, so the BE can trust it without asking the service again.

## 3. Service API

Every endpoint requires the `Authorization: Bearer <key>` header (changed from `x-api-key` on 2026-12-11, see `2026-12-11-admin-login-bearer-design.md`). A missing or wrong key returns `401 UNAUTHORIZED`. For the WebSocket this happens during the handshake (section 4.1).

| Endpoint | Purpose |
|---|---|
| `WS /faces/stream?mode=enroll\|search&…` | Stream camera images; the server guides the user, then enrolls / searches by itself |
| `POST /faces` | Enroll from existing images (multipart) |
| `POST /faces/search` | Search from existing images (multipart) |
| `GET /faces` | List users who have a face: `[{user_id, name, created_at, template_id}]` |
| `DELETE /faces/{user_id}` | Delete the user, their template and enrollment images |

The internal evaluation endpoints stay as they are: `/api/attempts`, `/api/stats`, `/api/images/…`.

The routes `/api/users…` and `/api/identify` are replaced by the `/faces…` routes above.

### 3.1 Field checks: presence only

The service checks that **required fields are present**. It does not validate values, and it never rejects extra input.

- **Missing required field** → `422 INVALID_REQUEST`, with `detail` naming the field, for example `"missing user_id"`. A field that is present but empty counts as missing.
- **Unknown fields** are ignored. So are fields that do not apply to the current mode (for example `user_id` in search, `top_k` in enroll).
- **Values are read leniently, never rejected:**

  | Field | How the value is read |
  |---|---|
  | `mode` | `enroll` (case-insensitive) means enroll; **any other value means search**. Search is read-only, so a typo can never write data |
  | `user_id` | any non-empty string, used as-is. A JSON/form integer becomes its string form |
  | `name` | trimmed and cut to 100 characters; empty → `user_id` |
  | `overwrite`, `hints` | `true`, `1`, `yes` (case-insensitive) → true; anything else → false |
  | `top_k` | parsed as an integer and clamped to 1–20; unparseable → 5 |
  | `user_ids` | any strings; ids that are not enrolled simply match nothing |

- Because `user_id` is no longer format-checked, it must never be used to build a file path. Enrollment images are stored under `enroll/<sha256(user_id)[:16]>/`. `DELETE /faces/{user_id}` accepts any characters (path-encoded).

**Ruling:** the earlier `user_id` format rule (1–64 chars of letters, digits and `. _ @ -`) and the `INVALID_USER_ID` / `INVALID_NAME` codes are dropped.
**Why:** the integrating BE owns its ids; the service should not reject what the BE considers valid.
**Cost if wrong:** odd ids (very long, with spaces or slashes) are stored as-is and show up that way in the Stats page.

Limits that protect the service are not field checks and still apply: the number of images (`TOO_MANY_IMAGES`), image size limits, and connection limits.

**Required fields:**

| Endpoint | Required |
|---|---|
| `WS /faces/stream` | `mode`; `user_id` when `mode=enroll` |
| `POST /faces` | `user_id`, `images` (at least one file) |
| `POST /faces/search` | `images` (at least one file) |

## 4. WebSocket `/faces/stream`

### 4.1 Connecting (BE → service)

```
wss://<face>/faces/stream?mode=search&top_k=5&user_ids=tyan&user_ids=hieuthuhai
wss://<face>/faces/stream?mode=enroll&user_id=hieuthuhai&name=HIEUTHUHAI&overwrite=false
Header: Authorization: Bearer <key>
```

| Param | Mode | Default | Notes |
|---|---|---|---|
| `mode` | both | **required** | `enroll`, otherwise search (section 3.1) |
| `user_id` | enroll | **required** | the user is created if it does not exist |
| `name` | enroll | `= user_id` | only used when the user is created |
| `overwrite` | enroll | `false` | if the user already has a template and this is false → `409 FACE_EXISTS` at the handshake |
| `top_k` | search | `5` | clamped to 1–20 |
| `user_ids` | search | all users | repeat to search within a group; a single id is 1:1 verification |
| `hints` | both | `false` | `true` makes the server send resolution hints (section 4.2) |

**Checks at the handshake.** Before accepting the WebSocket, the server runs every check that does not need a frame. On failure it **does not open the socket**; it answers the upgrade request with a plain HTTP response whose body is `{code, message, detail?}`, the same as REST:

| Check | HTTP response |
|---|---|
| Missing or wrong Bearer key | `401 UNAUTHORIZED` |
| Too many open connections for this key | `429 TOO_MANY_CONNECTIONS` |
| Missing required field | `422 INVALID_REQUEST`, `detail: "missing <field>"` |
| `mode=enroll`, `overwrite` false, and the user already has a face | `409 FACE_EXISTS` |

Only after all of these pass does the server accept the socket and send `ready`. This uses the ASGI "WebSocket Denial Response" extension (`websocket.http.response`). It is supported by every uvicorn WebSocket backend and by Starlette's `TestClient` in the installed versions.

Notes for clients:
- Node's `ws` library reports a rejected handshake through the `unexpected-response` event, with the status code and a readable body (see section 9.2).
- A browser cannot read the status of a failed handshake; it only sees `error` followed by `close` with code `1006`. Only the internal demo pages connect from a browser, and they send the key as the WS subprotocol `bearer, <key>` after an admin login (`2026-12-11-admin-login-bearer-design.md`).

### 4.2 Messages up (FE → BE → service)

- Each message is one JPEG image as binary: the raw camera image, not mirrored.
- **Pacing:**
  - The FE sends the next frame only after it receives the reply to the previous one, and at least 150 ms apart.
  - If the FE sends a burst, the server processes only the newest frame and drops the others still waiting.
- The FE never has to send a text message. To cancel, the FE (or BE) closes the connection. Text messages are ignored.

#### Frame size: handled by the server; hints only on request

**The server does not require any particular size.** Landscape, portrait, large or small frames are all accepted and normalized on the server (section 5.1 step 1). A wrong size from the FE does not break the flow.

| Frame received | What the server does |
|---|---|
| Long side ≤ `max_frame_side` (1920) and file ≤ `max_frame_bytes` (300 KB) | Accepted. The server downscales it (never upscales) for processing |
| Over either limit | Dropped without decoding. Reply: `guide` with `FRAME_TOO_LARGE` |
| Cannot be decoded | Dropped. Reply: `guide` with `INVALID_IMAGE` |
| `max_bad_frames` (5) dropped frames in a row (too large or undecodable) | Send `error FRAME_TOO_LARGE` or `INVALID_IMAGE`, close with `4400` |

The size is read from the JPEG header **before decoding**, so a small file that declares a huge size (for example 20000×20000) cannot exhaust memory.

**Default FE setting** (without `hints`): the raw camera image, downscaled so its long side is ≤ 640, JPEG quality 0.85. That is about 40–80 KB per frame.

**Resolution hints: only when connecting with `hints=true`.** Then `ready` and `collect` carry an extra `resolution: {long_side, quality}`, and the server sends an extra `type: "resolution"` message when a collection is aborted. Without `hints`, no message has this field and the `resolution` message is never sent.

| Phase | `long_side` | `quality` | Approx. size |
|---|---|---|---|
| Guidance (WAIT) | 320 | 0.6 | ~10–20 KB |
| Collect (COLLECT) | 640 | 0.85 | ~40–80 KB |

Following the hints cuts guidance bandwidth to about a quarter: ~75 KB/s instead of ~300 KB/s. A FE that turns on `hints` but ignores them still works.

**Ruling:** hints are off by default and sent only with `hints=true`; the server always normalizes.
**Why:** a default FE sees nothing about resolution, so nobody mistakes it for a requirement; whoever needs to save bandwidth turns it on.
**Cost if wrong:** the default integration uses more bandwidth; on weak networks guidance is slower.

**Mandatory FE rule: keep the camera's aspect ratio.**
- Scale both sides by the same factor. Never draw the video into a canvas with a different ratio, for example 16:9 video into a 640×480 canvas.
- A stretched image skews the pose estimate and the embedding. For enroll, it also ruins the stored template.
- The server cannot reliably detect stretching. It only adds a warning `detail` when the frame ratio is not one of the common camera ratios (4:3, 16:9, 1:1 and their portrait versions, ±3%).

Real data in `data/images/` today (93 images): 85 at 640×480 (laptop webcams), 8 at 480×640 (phones held upright), 50–118 KB at quality 0.9.

### 4.3 Messages down (service → BE → FE), JSON text

| `type` | When | Example |
|---|---|---|
| `ready` | right after the socket is accepted | search: `{"type":"ready","mode":"search"}`<br>enroll: `{"type":"ready","mode":"enroll","target":{"cx":0.5,"cy":0.45,"w":0.45,"aspect":1.3}}` |
| `guide` | after each processed frame | `{"type":"guide","state":"wait","code":"FAR","message":"Đưa mặt lại gần hơn","box":[0.41,0.30,0.55,0.52]}` |
| `collect` | stable long enough; collecting starts | `{"type":"collect"}` |
| `guide` | while collecting | `{"type":"guide","state":"collect","code":"OK","message":"Giữ yên…","progress":0.6}` |
| `resolution` | **only with `hints=true`**: collection aborted, back to guidance | `{"type":"resolution","resolution":{"long_side":320,"quality":0.6}}`, together with a `guide` giving the reason |
| `processing` | running the match / saving the template | `{"type":"processing"}` |
| `result` | done; the server closes the socket (code `1000`) | see section 6 |
| `error` | failure after the socket was accepted; the server closes it | `{"type":"error","code":"TIMEOUT","message":"Không lấy được ảnh đạt chuẩn, vui lòng thử lại","main_reason":"DARK"}` |

Notes:
- `box` is the normalized 0–1 box of the main face on the raw (unmirrored) image, only for the FE to draw if it wants. The main face is the largest one. A FE that shows the video mirrored must flip the box's x axis.
- `target` (enroll only) is the oval the user must place their face in; see section 4.4. The server judges face position and size against exactly this area.
- `progress` during collect goes from 0 to 1: good frames so far divided by frames needed.
- `message` is Vietnamese; the FE shows it verbatim.
- With `hints=true`, `ready` and `collect` also carry `resolution`:
  - `{"type":"ready","mode":"search","resolution":{"long_side":320,"quality":0.6}}`
  - `{"type":"collect","resolution":{"long_side":640,"quality":0.85}}`

  All three hint-carrying messages use the same shape, so the FE needs one line: `if (m.resolution) …`.
- `detail` (optional, English, in `guide` and `error`) is for developers and is not shown to users. The server adds it when the cause may be on the FE side. Examples:
  - `"frame 320x240: face 60px < min_face_px 80"`: the face is small because the frame is small, not because the user is far away;
  - `"frame 2560x1440 exceeds max_frame_side 1920"`;
  - `"unusual aspect ratio 1.07, image may be stretched"`.

**`code` values in `guide`:**

| code | default message |
|---|---|
| `NO_FACE` | Không thấy khuôn mặt |
| `MULTI` | Chỉ để một người trong khung |
| `EDGE` | Khuôn mặt bị khuất mép khung |
| `FAR` | Đưa mặt lại gần hơn |
| `NEAR` | Lùi ra xa một chút (enroll only) |
| `MOVE_LEFT` | Dịch sang trái (enroll only) |
| `MOVE_RIGHT` | Dịch sang phải (enroll only) |
| `MOVE_UP` | Dịch lên trên (enroll only) |
| `MOVE_DOWN` | Dịch xuống dưới (enroll only) |
| `POSE` | Nhìn thẳng vào camera |
| `DARK` | Thiếu sáng, hãy ra chỗ sáng hơn |
| `BRIGHT` | Quá sáng |
| `BLUR` | Giữ yên |
| `LOW_QUALITY` | Ảnh chưa đủ rõ, giữ yên và nhìn thẳng |
| `INVALID_IMAGE` | Ảnh không hợp lệ |
| `FRAME_TOO_LARGE` | Ảnh không hợp lệ (developers: see `detail`) |
| `OK` | Giữ yên… |

The "(enroll only)" notes are not part of the message.

### 4.4 Enroll guidance oval

The server owns the oval definition. The FE only draws the `target` it receives in `ready`; it never sets the position or size itself.

`target = {cx, cy, w, aspect}`, with the same definition as today's [`guidance.js`](../../../static/js/guidance.js):
- Normalized 0–1 coordinates on the **mirrored** frame, i.e. exactly what the user sees.
- `cx`, `cy`: oval centre; `cx` relative to the frame width, `cy` to the frame height.
- `w`: oval width as a fraction of the frame width.
- `aspect`: height/width **in pixels**. Vertical radius = horizontal radius × `aspect`, whether the frame is landscape or portrait.

**The FE draws:**
- The oval once, with the area outside it darkened.
- A green outline when `code === "OK"`, red otherwise.
- During collect, a progress ring around the oval following `progress`.
- Optionally, the zigzag hairline marker, computed from `target` like today's `hairlinePath()`.

The oval is static, so it never lags. Only the outline colour, the progress ring and the text follow the server's reply rate, about 4–6 times a second.

**The server judges** (replacing `OFF_CENTER` and the "60% of frame" threshold of the earlier draft). The server receives the image **unmirrored**, so it flips the box's x axis before comparing with `target`, so left/right match what the user sees:
1. `dx` = face centre − `cx` (relative to width), `dy` = face centre − `cy` (relative to height).
2. If `|dx|` or `|dy|` > `max_offset` (0.08), report the axis with the larger offset:
   - `dx > 0` → `MOVE_LEFT`, `dx < 0` → `MOVE_RIGHT`;
   - `dy > 0` → `MOVE_UP`, `dy < 0` → `MOVE_DOWN`.
3. `ratio` = face width / `w`. `ratio < min_ratio` (0.70) → `FAR`; `ratio > max_ratio` (1.05) → `NEAR`.
4. `min_face_px` still applies afterwards, so the face always has enough pixels for AdaFace.

**Recalibration needed:** 0.70 / 1.05 / 0.08 were tuned on MediaPipe's box (the hull of its 478 landmarks). SCRFD's box is a little larger, especially around the forehead. The implementation must recalibrate these on the images in `data/images/`. The saved enroll images were captured only when the old MediaPipe oval check said OK, so their SCRFD measurements show what "inside the oval" looks like.

**Ruling:** `target` lives in `[stream.enroll]` of `config.toml`; the BE cannot pass it in the URL.
**Why:** every client shares one standard for enrollment images.
**Cost if wrong:** a custom UI that wants a different oval needs a service config change.

### 4.5 Time and limits

| Limit | Value | When exceeded |
|---|---|---|
| Total connection lifetime | 60 s | `error TIMEOUT`, close `4408` |
| No frame received | 10 s | `error IDLE`, close `4408` |
| Concurrent connections per API key | 20 | rejected at the handshake with `429 TOO_MANY_CONNECTIONS` |

## 5. Server-side processing

### 5.1 Per frame

1. **Read the header, decode and normalize:**
   - Read the size from the image header. Over `max_frame_side` or `max_frame_bytes` → `FRAME_TOO_LARGE`, without decoding.
   - Decode. Failure → `INVALID_IMAGE`.
   - Downscale so the long side is ≤ `collect_long_side` (640). Smaller images are kept as they are, never upscaled. Every later step works on this normalized image, so large and small client frames are judged on the same scale.
   - During guidance, SCRFD may run on a further-downscaled copy at `guide_long_side` (320) for speed. Boxes and landmarks are mapped back to the normalized image's coordinates.
   - A late frame (for example still at 320 right after the server sent `collect`) is not rejected. It is judged like any other frame.
2. **SCRFD** gives boxes, 5 landmarks and `det_score`. Faces with `det_score < det_score_min` (0.6) are dropped.
3. **Background faces:** a face narrower than `background_ratio` (0.6) × the largest face is ignored.
   - No face left → `NO_FACE`.
   - Two or more faces left → `MULTI`.
4. **Position and size** (on the normalized image from step 1; see the note after this list for the pixel threshold):
   - Box touching the frame edge → `EDGE`.
   - Face narrower than the threshold (enroll 80 px, search 40 px) → `FAR`.
   - Enroll only: judged against the oval `target` → `MOVE_*`, `FAR` or `NEAR` (section 4.4).
5. **Head pose from the 5 landmarks.** Notation: left eye L, right eye R, nose N, mouth-left ML, mouth-right MR; E is the midpoint of L–R, M the midpoint of ML–MR.
   - roll = angle of the vector L→R against the horizontal.
   - yaw ≈ asin(clamp(2·d/|L−R|, −1, 1)), where d is the signed distance from N to the perpendicular bisector of L–R.
   - pitch ≈ a calibrated function of t = |N−E| / |M−E| around a neutral value t₀ ≈ 0.55. t₀ and the coefficients are calibrated on images with known angles and recorded in the tests.
   - Over the limits → `POSE`:

     | | yaw | pitch | roll |
     |---|---|---|---|
     | enroll | 15° | 15° | 10° |
     | search | 30° | 25° | 25° |

6. **Brightness / sharpness**, measured on the aligned face crop (112×112, greyscale):
   - mean brightness outside the allowed range → `DARK` / `BRIGHT` (enroll 70–200, search 50–220);
   - Laplacian variance below the threshold → `BLUR`. The threshold is recalibrated for the 112 px crop and recorded in the tests.
7. **AdaFace** runs only on frames that passed the steps above, giving the embedding and its norm.
   - norm < `min_norm` (15) → `LOW_QUALITY`.
   - Otherwise the frame is **OK**.
8. **Position continuity:** during collect, if the main face's box has IoU < 0.3 with the previous OK frame's box, the frame is not OK (likely a different person, or tracking lost).

**The `min_face_px` threshold in step 4:**
- **Guidance (WAIT):** scaled by `frame long side / collect_long_side` when the frame is smaller than 640. A FE that follows the 320 hint is then not told `FAR` by mistake, since at 320 a face has only half the pixels.
- **Collect (COLLECT):** real pixels, not scaled. The face fed to AdaFace must really have enough pixels. A frame that is too small is therefore caught by `FAR` with a `detail` giving the frame size; no separate rule for small frames is needed. For example, a FE that sends 320×240 for the whole session will almost never get through collect when enrolling (which needs a face ≥ 80 px), and the developer sees why in `detail`.

Step 7 (AdaFace) runs only during collect, so each guidance frame costs a single SCRFD pass.

**Ruling:** `LOW_QUALITY` therefore appears only during collect.
**Why:** guidance must be light and fast.
**Cost if wrong:** a user can reach collect and then be aborted for a low norm.

### 5.2 Connection state machine

```
        OK continuously ≥ settle_ms                     ≥ min_frames and ≥ collect_ms
WAIT ───────────────────────────────────► COLLECT ─────────────────────────────────► MATCH ──► result
 ▲   send collect (+ raise hint if hints)   │                                         │
 │                                          │ OK lost > lose_ms, or MULTI,            │ same-person
 └──────────────────────────────────────────┤ or past collect_max_ms without frames   │ check fails
   guide with reason (+ lower hint if hints) └─────────────────────────────────────────┘
```

| Parameter | enroll | search |
|---|---|---|
| `settle_ms`: OK time required before collecting | 1000 | 300 |
| `collect_ms`: minimum collect time | 1500 | 1000 |
| `collect_max_ms`: maximum collect time | 3000 | 2500 |
| `lose_ms`: tolerated temporary loss of OK | 200 | 300 |
| `min_frames`: minimum OK frames | 3 | 3 |

**During COLLECT:**
- OK frames are kept with their embedding and norm.
- Non-OK frames are dropped, but do not abort the collection while the loss lasts no longer than `lose_ms`.
- `MULTI` aborts immediately.

**Same-person check**, before MATCH:
1. Take the frame with the highest norm as the anchor.
2. Drop frames whose cosine with the anchor is below `consistency_min` (0.5).
3. If ≥ 2 frames, or ≥ 1/3 of all frames, are dropped, abort the collection with a `guide` code `MULTI`.
4. If fewer than `min_frames` remain after dropping, keep collecting up to `collect_max_ms`.

**MATCH:**
- Take the `top_k_frames` (3) frames with the highest norm, average their embeddings and normalize.
- **search:** cosine against every user's current template, or only those in `user_ids` if given.
  - `matched` is the top user if their score is ≥ `threshold`.
  - Log one unlabeled attempt with **every user's score**, so statistics are not skewed by a `user_ids` filter.
- **enroll:** create the user if needed, then store the template (replacing the old one if `overwrite`). Store the frames used in `enroll_frames`.
- Images kept: the best frame of each attempt, and the frames used for enrollment, all as the normalized images from step 1 (long side ≤ 640).

These values live in `config.toml`, in two groups `[stream.enroll]` and `[stream.search]`.

## 6. Result format

Shared by the WebSocket `result` message and the REST responses. REST has no `"type"` field.

**search: matched**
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

**search: no match:** as above, but `"status": "no_match"` and `"matched": null`.

**enroll: success**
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

**REST failure** (uploaded images not good enough, HTTP 422):
```json
{ "status": "failed", "code": "NOT_ENOUGH_GOOD_FRAMES", "main_reason": "NO_FACE",
  "message": "Không đủ ảnh tốt, vui lòng quét lại (Không thấy khuôn mặt)",
  "frames": [ { "index": 0, "accepted": false, "code": "NO_FACE", "message": "Không thấy khuôn mặt" } ] }
```

On the WebSocket, failures after the socket is open are reported with an `error` message (section 4.3). On timeout, `main_reason` is the most frequent reason across the frames.

## 7. REST API

```bash
# Enroll from existing images (2–8 images)
curl -X POST https://<face>/faces -H 'Authorization: Bearer …' \
  -F 'user_id="hieuthuhai"' -F 'name="HIEUTHUHAI"' -F 'overwrite="false"' \
  -F 'images=@1.jpg' -F 'images=@2.jpg' -F 'images=@3.jpg'

# Search from existing images
curl -X POST https://<face>/faces/search -H 'Authorization: Bearer …' \
  -F 'top_k="5"' -F 'user_ids="tyan"' -F 'user_ids="hieuthuhai"' \
  -F 'images=@q1.jpg' -F 'images=@q2.jpg' -F 'images=@q3.jpg'

# List / delete
curl https://<face>/faces -H 'Authorization: Bearer …'
curl -X DELETE https://<face>/faces/hieuthuhai -H 'Authorization: Bearer …'
```

- Uploaded images go through the steps of section 5.1 (with the mode's thresholds), the same-person check, then MATCH. The time-based state machine does not apply.
- Fields are checked for presence only (section 3.1).
- Enroll with `overwrite=false` when the user already has a template → `409 FACE_EXISTS`.

## 8. Error codes

| HTTP | WS close (after accept) | `code` | When |
|---|---|---|---|
| 401 | — | `UNAUTHORIZED` | missing or wrong Bearer key (WS: at the handshake) |
| 404 | — | `USER_NOT_FOUND` | deleting a user that does not exist |
| 409 | `4409` | `FACE_EXISTS` | enroll with `overwrite=false` when the user already has a face. WS: checked at the handshake; `4409` only if another connection enrolled the same user while this one was collecting |
| 422 | — | `INVALID_REQUEST` | a required field is missing (section 3.1); `detail` names it |
| 422 | — | `TOO_MANY_IMAGES` | REST: more than `max_images` files |
| 422 | `4400` | `FRAME_TOO_LARGE`, `INVALID_IMAGE` | REST: an uploaded image is over the limits or broken. WS: `max_bad_frames` such frames in a row |
| 422 | — | `NOT_ENOUGH_GOOD_FRAMES` | REST: uploaded images are not good enough |
| 429 | — | `TOO_MANY_CONNECTIONS` | WS: over the per-key connection limit, at the handshake |
| — | `4408` | `TIMEOUT`, `IDLE` | WS: time limits |
| — | `1000` | — | WS: normal close after `result` |

Every error carries a body or message of the form `{code, message, detail?}`, with `message` in Vietnamese. WS close codes only occur after the socket was accepted; everything that can be decided before the first frame is an HTTP response at the handshake.

## 9. Integration samples

### 9.1 FE (~30 lines, no library)

```js
video.srcObject = await navigator.mediaDevices.getUserMedia({
  video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false,
});
await video.play();

const ws = new WebSocket(`${BE_WS}/face/stream?mode=search`);   // the BE's endpoint, using its own auth
ws.binaryType = "arraybuffer";
let longSide = 640, quality = 0.85, waiting = false;           // default setting, no need to change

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
  const s = Math.min(1, longSide / Math.max(vw, vh));          // downscale only, keep the camera's ratio
  canvas.width = Math.round(vw * s); canvas.height = Math.round(vh * s);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob(b => { waiting = true; ws.send(b); }, "image/jpeg", quality);
}, 150);
ws.onclose = () => clearInterval(timer);
```

- **Optional bandwidth saving:** the BE connects to the service with `hints=true`, and the FE adds one line in `onmessage`:
  ```js
  if (m.resolution) ({ long_side: longSide, quality } = m.resolution);
  ```
- The displayed video may be mirrored with CSS. The image drawn on the canvas for sending is **not** mirrored.
- The video container should set `aspect-ratio` to `videoWidth / videoHeight` so `box` and the oval line up with the picture, as [`capture.js`](../../../static/js/capture.js) does today.

**Extra for enroll: drawing the oval** (~20 lines, ported from `_draw()` in `capture.js`). Store `target` when `ready` arrives, then call `drawOval(m.code === "OK", m.progress || 0)` after each `guide`:

```js
let target = null;                     // in onmessage: if (m.type === "ready") target = m.target;
function drawOval(ok, progress) {
  if (!target) return;
  const W = overlay.width = overlay.clientWidth, H = overlay.height = overlay.clientHeight;
  const ctx = overlay.getContext("2d");
  const cx = target.cx * W, cy = target.cy * H, rx = target.w * W / 2, ry = rx * target.aspect;
  ctx.fillStyle = "rgba(0,0,0,0.45)";                         // darken outside the oval
  ctx.beginPath(); ctx.rect(0, 0, W, H); ctx.ellipse(cx, cy, rx, ry, 0, 0, 2 * Math.PI, true); ctx.fill("evenodd");
  ctx.lineWidth = 4; ctx.strokeStyle = ok ? "#22c55e" : "#ef4444";
  ctx.beginPath(); ctx.ellipse(cx, cy, rx, ry, 0, 0, 2 * Math.PI); ctx.stroke();
  if (progress > 0) {                                          // progress ring while collecting
    ctx.lineWidth = 8; ctx.strokeStyle = "#22c55e";
    ctx.beginPath(); ctx.ellipse(cx, cy, rx + 10, ry + 10, 0, -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * progress); ctx.stroke();
  }
}
```

`overlay` is a canvas laid over the video, at the same display size. The oval uses mirrored coordinates, so it lines up with a CSS-mirrored video.

### 9.2 BE proxy (Node, ~30 lines)

```js
wss.on("connection", async (client, req) => {
  const user = await authenticate(req);                       // the BE's own auth
  if (!user) return client.close(4401);
  const mode = new URL(req.url, "http://x").searchParams.get("mode");
  const q = mode === "enroll"
    ? `mode=enroll&user_id=${encodeURIComponent(user.id)}&name=${encodeURIComponent(user.name)}&overwrite=true`
    : `mode=search&top_k=5`;
  const face = new WebSocket(`${FACE_WS}/faces/stream?${q}`, { headers: { Authorization: `Bearer ${FACE_API_KEY}` } });
  face.binaryType = "arraybuffer";
  face.on("unexpected-response", (_req, res) => {             // rejected at the handshake (401/409/422/429)
    let body = ""; res.on("data", c => (body += c));
    res.on("end", () => { client.send(JSON.stringify({ type: "error", ...JSON.parse(body) })); client.close(4000 + res.statusCode); });
  });
  client.on("message", d => face.readyState === 1 && face.send(d));
  face.on("message", d => {
    const m = JSON.parse(d);
    if (m.type === "result") handleBusiness(user, m);        // a result the BE can trust
    client.send(d.toString());
  });
  client.on("close", () => face.close());
  face.on("close", code => client.close(code));
});
```

The BE turns a handshake rejection into an `error` message for its own client, so the FE handles every failure the same way.

The BE's reverse proxy or load balancer must allow WebSocket upgrades (the `Upgrade` header). A timeout of at least 90 s is recommended.

## 10. Service configuration (`config.toml`)

```toml
api_keys = []            # or env FACE_API_KEYS (comma-separated); never commit real keys
threshold = 0.4
min_norm = 15.0
top_k_frames = 3
consistency_min = 0.5
max_frame_bytes = 300000
max_frame_side = 1920     # max long side, read from the header before decoding
max_bad_frames = 5        # consecutive too-large / broken frames before closing
collect_long_side = 640   # the server normalizes every frame to long side ≤ this; also the collect hint
collect_quality = 0.85    # collect hint
guide_long_side = 320     # guidance hint; guidance SCRFD may run at this size
guide_quality = 0.6
stream_timeout_s = 60
stream_idle_s = 10
max_connections_per_key = 20

[stream.enroll]
target = { cx = 0.5, cy = 0.45, w = 0.45, aspect = 1.3 }   # oval, sent to the FE in ready (section 4.4)
max_offset = 0.08         # max centre offset from the oval
min_ratio = 0.70          # face width / oval width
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

## 11. Changes from the current code

| Area | Now | After |
|---|---|---|
| Guidance and frame selection | MediaPipe + `guidance.js` / `capture.js` in the browser | Python on the server (section 5); MediaPipe and `static/vendor/tasks-vision` removed |
| Quality checks | `app/pipeline/quality.py` on uploaded images | Extended with pose, brightness/sharpness and the same-person check; shared by REST and the stream |
| Routes | `/api/users…`, `/api/identify` | `/faces`, `/faces/search`, `DELETE /faces/{user_id}`, `WS /faces/stream` |
| Auth | None | `x-api-key` on every route except static files and `/api/health`; WS rejected at the handshake |
| Field checks | `user_id` format and name validated | Presence only (section 3.1); enrollment image paths use a hash of `user_id` |
| Enroll oval | Defined and judged by the FE in `guidance.js` | Defined (`target` in `ready`) and judged by the server; the FE only draws it (section 4.4) |
| Result format | `matched_user_id`, `top5` | `status`, `matched`, `results` (section 6) |
| Demo `enroll` / `identify` pages | Call `/api/...` on the same origin | Use `WS /faces/stream` (see the note below) |
| Stats page, `/api/attempts`, `/api/stats` | As is | Unchanged; stream attempts are logged like `/api/identify` attempts |

**Ruling: internal demo pages.** Superseded on 2026-12-11: `demo_mode` was removed; the demo pages log in as admin and send the key as the WS subprotocol `bearer, <key>` (see `2026-12-11-admin-login-bearer-design.md`).

## 12. Testing

- **Unit:**
  - pose from 5 landmarks, on synthetic landmarks with known yaw/pitch/roll;
  - brightness/sharpness on the crop;
  - oval judging: x axis flipped the right way (face to the right on the mirrored view → `MOVE_LEFT`), the larger offset axis wins, `FAR`/`NEAR` by `min_ratio`/`max_ratio`, landscape and portrait frames;
  - normalization: landscape 640×480, portrait 480×640, 1280×720 downscaled to 640×360, 320×240 kept;
  - image limits: a file > 300 KB, a long side > 1920, and a small JPEG declaring 20000×20000 in its header are all rejected without decoding;
  - `detail` when the face is small because the frame is small, and when the aspect ratio is unusual;
  - same-person check with synthetic embeddings (two groups of vectors);
  - state machine with timestamped synthetic frame results: settle, short loss, long loss, MULTI, past `collect_max_ms`, timeout, idle;
  - lenient field reading: `mode` typo → search, `top_k=abc` → 5, `top_k=50` → 20, `overwrite=yes` → true.
- **API:**
  - REST `/faces`, `/faces/search`: `user_ids`, `top_k`, `overwrite` / `FACE_EXISTS`, 401 without a key, 422 `INVALID_REQUEST` only for missing required fields, unknown fields ignored;
  - WebSocket through `TestClient.websocket_connect` with a fake pipeline: message order `ready → guide… → collect → … → result`; enroll's `ready` has `target` from config and search's does not; handshake rejections return HTTP 401/409/422/429 with a JSON body and no socket; close codes after accept are correct;
  - by default no `resolution` field and no `resolution` message; with `hints=true` they appear in `ready`, `collect` and on abort;
  - a client that ignores all hints and sends 640×480 throughout still gets a `result`;
  - `max_bad_frames` too-large frames in a row close with `4400` and `FRAME_TOO_LARGE`.
- **Browser:** headless Chrome with a fake camera (y4m file), through the demo stream pages. Check the guidance text and the result, with and without `hints=true`.

## 13. Left to the implementer

- Module layout (for example `app/stream/session.py` for the state machine, `app/pipeline/pose.py`).
- Running SCRFD at `det_size` 320 for guidance frames, if measurements show a need.
- GPU scheduling across connections: a shared queue, or batching over short time windows.
