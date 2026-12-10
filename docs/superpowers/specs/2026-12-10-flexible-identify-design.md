# Flexible identify session — design

Date: 2026-12-10 · Extends [2026-12-10-face-recognition-eval-design.md](2026-12-10-face-recognition-eval-design.md)

## Intent

Identify will be used when a user joins a conference room: they sit in front of their own camera (webcam,
roughly 0.4–1.5 m away) and the system works out who they are.
Registration stays strict (centred, frontal, well lit) because the template is built from it.
Recognition must be loose: the person does not line up with an oval, may sit nearer or farther, and may be slightly
turned. The operator no longer picks "who is being tested"; the system searches the database and answers with a
name or "unknown".

## Goals

- One **identify session**: start the camera, keep capturing and trying until the face is identified (or a stop
  rule says "unknown"), then show the result and stop. No oval, no "move left/closer" guidance.
- Accept a single face anywhere in the frame at normal webcam distances, with moderate head turn.
- Result shown as the matched name (or "Không nhận ra"), not ĐÚNG/SAI.
- No label chosen before scanning; ground truth is added afterwards on the Stats page.
- FAR / FRR / EER / FTA keep working, computed only from labeled attempts.

## Non-goals

- More than one face in frame: not searched; nothing is sent (see the multi-face notice below).
  **Background faces don't count** (added after first real-camera test, where a colleague behind the user got
  every attempt rejected): a face narrower than `background_ratio = 0.6` × the widest face is treated as background
  and ignored, on both server (SCRFD) and client (MediaPipe, `numFaces: 4`), for **both enroll and identify**
  (enroll was blocked the same way). Only a comparably sized second face counts as "more than one face".
  The embedding only ever uses the aligned 112×112 crop of the main face, so background faces cannot leak in.
- Enroll oval gets a V-shaped zigzag "put your hairline here" guide inside its upper part (`hairlinePath` in
  `guidance.js`), placed where the top of the face landmarks sits when the face is 0.85 × the oval width and centred.
  Visual only; it changes colour with the oval and adds no check.
- Always-on monitoring of a room, multiple people, long-range (> ~2 m) recognition, liveness / anti-spoofing.
- Changing the registration flow or its strict checks.
- Session-level statistics (stats stay per attempt).

## Anti-goals

- Loosening must not turn bad captures into confident wrong names. The server quality gate (`min_norm`) stays
  as the guard; a too-far/blurry face is rejected with a reason, not matched.
- A session must not loop forever on someone who isn't registered.

## Approaches considered

1. **Relaxed one-tap scan** — button per scan, loose capture, one attempt per tap. Simple, but a single bad
   attempt ends in failure and the user must tap again.
2. **Always-on room mode** — camera always on, auto-identify each new arrival. Chosen first, then narrowed by the
   user: the camera faces one seated person, and it only needs to run until that person is identified.
3. **Identify session (chosen)** — approach 1's loose capture, retried automatically until identified or a stop
   rule fires. Keeps the "no button per attempt" benefit of 2 without arrival/leave detection.
4. Server-only relaxation (keep oval guidance) — rejected: doesn't solve position/distance.

## Design

### Server

- New config keys for identify only (enroll keeps current values):
  - `identify_min_face_px = 40` (enroll keeps `min_face_px = 80`).
  - `identify_min_good_frames = 2` (same value today; separate key so it can be tuned).
- `FacePipeline.process(images, profile)` takes a profile (`"enroll"` | `"identify"`) selecting those values.
  `check_detections` gets the min face size as an argument instead of reading `s.min_face_px` directly.
- `min_norm`, `det_score_min`, `det_count_thresh`, multi-face rejection: unchanged for both profiles.
- `POST /api/identify`: `true_person_id` form field removed (ignored if sent). Attempts are stored **unlabeled**.
- Response for a scored attempt: `matched_person_id`, `matched_name`, `top5`, `threshold`, `query_norm`,
  `frames`. `correct` is dropped.

### Labels / stats

- New column `attempts.labeled INTEGER NOT NULL DEFAULT 1` (existing rows keep their label semantics;
  migration by `ALTER TABLE` like `label_template_id`). New attempts are inserted with `labeled = 0`.
- New column `attempts.templates_json`: snapshot `{person_id: template_id}` of current templates at scan time,
  written for every new attempt (scored and rejected).
- `PATCH /api/attempts/{id}` body `{"true_person_id": <id> | null}` sets `labeled = 1`; `null` means stranger.
  Body `{"labeled": false}` returns it to unlabeled. Allowed person ids = persons in the snapshot
  (fallback for old rows: ids in `scores`, as today). `label_template_id` is set from the snapshot.
- `compute_stats` ignores attempts with `labeled = 0`; `/api/stats` also returns `n_unlabeled`.
- Stats page attempts table: label dropdown gets a first option "— chưa gắn nhãn —"; unlabeled rows highlighted;
  a filter "chỉ hiện chưa gắn nhãn"; a tile showing the unlabeled count.

### Client: identify session

Looser evaluator `evaluateLoose()` in `guidance.js` (pure, unit-tested); enroll's `evaluate()` untouched:

| Check | Identify |
|---|---|
| Faces | exactly 1 (0 → "Không thấy khuôn mặt", ≥2 → "Chỉ một người trong khung") |
| Position | anywhere, face box fully inside the frame |
| Size | face width ≥ 7% of frame width (~45 px at 640×480; seated up to ~1.5 m; server floor 40 px) |
| Pose | \|yaw\| ≤ 30°, \|pitch\| ≤ 25°, \|roll\| ≤ 25° |
| Brightness | 50–220 |
| Sharpness | ≥ 30 (half of enroll) |

Messages are shown only as a hint (no oval, no positioning instructions). Camera stays 640×480.

**Multi-face notice (user requirement):** whenever MediaPipe sees 2+ faces, the user is clearly notified: a
prominent warning banner "Có nhiều hơn một khuôn mặt — chỉ để một người trong khung" plus a red box around every
detected face. Capture pauses (any collect in progress is aborted) and resumes automatically once only one face
remains. Time spent with multiple faces still counts toward the 30 s session limit; if the session ends that way,
the result says so ("Không nhận diện được: có nhiều hơn một khuôn mặt").

Session flow:

1. User presses "Bắt đầu nhận diện". Camera starts.
2. **settle** — one acceptable face for 300 ms → **collect** 1.0 s, up to 5 frames (existing `selectFrames`).
   Losing the face for > 300 ms aborts back to settle.
3. Send one request to `/api/identify`. Each request is one logged attempt, as today.
4. Outcome:
   - scored, top1 ≥ server threshold → **done: identified**. Show name, stop camera.
   - rejected by server (quality/FTA) → retry from step 2 after 0.5 s.
   - scored, below threshold → retry; after **3** scored-below-threshold attempts → **done: "Không nhận ra"**.
   - overall **30 s** without a result → **done: "Không nhận diện được, hãy thử lại"**.
5. "Nhận diện lại" button starts a new session.

Note for evaluation: retrying up to 3 times gives an unregistered person up to 3 chances to cross the threshold,
so per-session false accepts are higher than the per-attempt FAR the Stats page shows.

Overlay: thin box around the detected face (green when acceptable), mirrored like the video; progress text
"Đang nhận diện… (lần 2)".

### Identify page layout

- Remove the "Người đang test" dropdown and its gating; "Quét tiếp" becomes "Nhận diện lại".
- Keep: threshold slider (display only), "Tắt camera".
- Result panel: matched name or "Không nhận ra", top-5 table of the final attempt, sent frames.
- Session panel: recent sessions (time, result, number of attempts), newest first, last 20, plus a link to
  Stats to label them.

### Tests

- Python: profile selection (40 px face accepted for identify, rejected for enroll); identify ignores
  `true_person_id`; new attempts unlabeled; PATCH labeling sets `labeled` and `label_template_id` from snapshot,
  including for rejected attempts; stats exclude unlabeled; DB migration on an old DB.
- JS (`node --test`): `evaluateLoose` cases (off-centre OK, small face, two faces, turned head); session outcome
  logic as a pure reducer (identified stops; rejected retries; 3 below-threshold → unknown; 30 s timeout).

## Left to the builder

- Whether the identify session is a new class or a mode flag on `FaceCapture`.
- Exact visual styling of the result and session list.
- README update (evaluation procedure: run sessions, then label attempts on the Stats page).
