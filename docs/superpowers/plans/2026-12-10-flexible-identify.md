# Flexible Identify Session Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Identify page runs a loose, self-retrying identify session (no label picked up front, no oval); attempts are stored unlabeled and labeled later on the Stats page.

**Architecture:** Server gets an `identify` quality profile (smaller min face) and unlabeled attempts with a template snapshot so they can be labeled later. Client gets a pure loose evaluator and a pure session reducer (both `node --test`ed), and `FaceCapture` gains an identify mode that uses them.

**Tech Stack:** FastAPI, SQLite, numpy, ONNX (unchanged); vanilla ES modules + MediaPipe Face Landmarker; pytest, `node --test`.

**Spec:** [docs/superpowers/specs/2026-12-10-flexible-identify-design.md](../specs/2026-12-10-flexible-identify-design.md)

## Global Constraints

- Enroll behaviour and thresholds unchanged: `min_face_px = 80`, `min_good_frames = 2`, strict `evaluate()` in `guidance.js`.
- Identify: `identify_min_face_px = 40`, `identify_min_good_frames = 2`.
- `min_norm`, `det_score_min`, `det_count_thresh`, server multi-face rejection unchanged for both profiles.
- Loose client gate: exactly 1 face; box fully inside frame; face width ≥ 0.07 of frame width (was 0.12, corrected in final review); |yaw| ≤ 30, |pitch| ≤ 25, |roll| ≤ 25; brightness 50–220; sharpness ≥ 30.
- Session: settle 300 ms → collect 1000 ms, up to 5 frames; rejected → retry after 500 ms; 3 scored-below-threshold → "Không nhận ra"; 30 s total → timeout. Camera 640×480.
- Multi-face copy: `"Có nhiều hơn một khuôn mặt — chỉ để một người trong khung"`; timeout-with-multi copy: `"Không nhận diện được: có nhiều hơn một khuôn mặt"`; timeout copy: `"Không nhận diện được, hãy thử lại"`; unknown copy: `"Không nhận ra"`.
- UI copy is Vietnamese, matching existing pages. No new dependencies.
- Old DBs must open: new columns added by `ALTER TABLE` migration like `label_template_id`; old rows `labeled = 1`.

## Review Focus

1. Old DB with labeled attempts → still counted in stats and re-labelable (test in Task 2 and Task 4).
2. Rejected attempt (no scores) labeled as an enrolled person → allowed via snapshot and counted in FTA genuine (Task 4 test `test_label_rejected_attempt_as_person`).
3. Person re-enrolled between scan and labeling → `label_template_id` comes from the snapshot, so the attempt becomes stale, not genuine against the new template (Task 4 test `test_label_after_reenroll_is_stale`).
4. Face goes 1 → 2 → 1 during collect → collect aborts, resumes, never sends a multi-face batch (Task 6 manual check; the abort decision is in `evaluateLoose` → MULTI, tested in Task 5).
5. Server reply arrives after the 30 s limit → the session ends with the server's outcome if it identified, otherwise timeout; never sends another request (Task 5 reducer test `result after timeout`).

---

### Task 1: Identify quality profile in the pipeline

**Files:**
- Modify: `app/config.py`, `config.toml`, `app/pipeline/quality.py`, `app/pipeline/service.py`
- Test: `tests/test_quality.py`, `tests/test_service.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `Settings.identify_min_face_px: int = 40`, `Settings.identify_min_good_frames: int = 2`;
  `check_detections(dets, s, min_face_px: int | None = None)` (None → `s.min_face_px`);
  `FacePipeline.process(images: list[bytes], profile: str = "enroll") -> ProcessResult`, profile ∈ {"enroll","identify"}, else `ValueError`.

- [ ] **Step 1: Failing tests**

```python
# tests/test_quality.py
def test_identify_min_face_px_override():
    assert check_detections([D(0.9, 50)], S)[0] == RejectCode.FACE_TOO_SMALL
    code, d = check_detections([D(0.9, 50)], S, min_face_px=S.identify_min_face_px)
    assert code is None and d is not None
    assert check_detections([D(0.9, 35)], S, min_face_px=40)[0] == RejectCode.FACE_TOO_SMALL

# tests/test_service.py — add face_w param to make_pipeline/FakeDetector (default keeps current box width)
def test_identify_profile_accepts_smaller_face():
    p = make_pipeline(norms=[30] * 10, face_w=50)
    assert not p.process([jpeg_bytes()] * 5).aggregate.ok
    assert p.process([jpeg_bytes()] * 5, profile="identify").aggregate.ok

def test_unknown_profile_raises():
    with pytest.raises(ValueError):
        make_pipeline(norms=[30]).process([jpeg_bytes()], profile="x")

# tests/test_config.py
def test_identify_defaults(tmp_path):
    s = load_settings(tmp_path / "missing.toml")
    assert (s.identify_min_face_px, s.identify_min_good_frames) == (40, 2)
```

- [ ] **Step 2:** `uv run pytest tests/test_quality.py tests/test_service.py tests/test_config.py -q` → new tests FAIL.
- [ ] **Step 3:** Implement the interfaces above; add both keys to `config.toml` with a comment `# chỉ dùng cho nhận diện`. `process` picks `(min_face_px, min_good_frames)` by profile and passes `min_good` to `aggregate`.
- [ ] **Step 4:** `uv run pytest -q` → all PASS (`FakePipeline.process` in `tests/test_api.py` gets `profile="enroll"` kwarg so API tests keep working).
- [ ] **Step 5:** `git commit -m "feat: identify quality profile with smaller min face size"`

### Task 2: DB — unlabeled attempts and template snapshot

**Files:**
- Modify: `app/db.py`
- Test: `tests/test_db.py`

**Interfaces:**
- Produces:
  - Columns `attempts.labeled INTEGER NOT NULL DEFAULT 1`, `attempts.templates_json TEXT` (migration adds them if missing).
  - `add_attempt(..., labeled: bool = True, templates: dict[int, int] | None = None)`.
  - `update_attempt(id, *, true_person_id=UNSET, excluded=UNSET, labeled=UNSET, label_template_id=UNSET)`.
  - Attempt dicts gain `"labeled": bool` and `"templates": dict[int, int] | None` (int keys).

- [ ] **Step 1: Failing tests**

```python
def test_unlabeled_attempt_with_snapshot_roundtrip(repo):
    aid = repo.add_attempt(**base_attempt(), labeled=False, templates={1: 7, 2: 9})  # base_attempt: existing kwargs helper or inline
    a = repo.get_attempt(aid)
    assert a["labeled"] is False and a["templates"] == {1: 7, 2: 9}
    repo.update_attempt(aid, true_person_id=2, labeled=True, label_template_id=9)
    a = repo.get_attempt(aid)
    assert (a["labeled"], a["true_person_id"], a["label_template_id"]) == (True, 2, 9)

def test_migration_adds_labeled_and_templates(tmp_path):
    # create attempts table without the two columns (copy pattern of test_attempt_stores_label_template_and_migrates_old_db),
    # insert one row, open Repo → row has labeled True, templates None
```

- [ ] **Step 2:** `uv run pytest tests/test_db.py -q` → FAIL.
- [ ] **Step 3:** Implement. Store `templates_json` as `json.dumps({str(k): v})`; read back with int keys.
- [ ] **Step 4:** `uv run pytest tests/test_db.py -q` → PASS.
- [ ] **Step 5:** `git commit -m "feat(db): unlabeled attempts with template snapshot"`

### Task 3: Metrics ignore unlabeled attempts

**Files:**
- Modify: `app/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces: `AttemptForStats.labeled: bool = True`; `compute_stats` result gains `"n_unlabeled": int`; unlabeled attempts contribute to nothing else (not FTA, not genuine/impostor, not reasons).

- [ ] **Step 1: Failing test**

```python
def test_unlabeled_attempts_ignored():
    cur = {1: 10}
    lab = AttemptForStats(1, "scored", None, [ScoreEntry(1, 10, 0.8)], 10)
    unl = [AttemptForStats(None, "scored", None, [ScoreEntry(1, 10, 0.9)], None, labeled=False),
           AttemptForStats(None, "rejected", "NO_FACE", [], None, labeled=False)]
    a, b = compute_stats([lab], cur, 0.4, 0.01), compute_stats([lab, *unl], cur, 0.4, 0.01)
    assert b["n_unlabeled"] == 2 and a["n_unlabeled"] == 0
    assert {k: v for k, v in a.items() if k != "n_unlabeled"} == {k: v for k, v in b.items() if k != "n_unlabeled"}
```

- [ ] **Step 2:** `uv run pytest tests/test_metrics.py -q` → FAIL.
- [ ] **Step 3:** Skip `labeled=False` at the top of the loop, counting them.
- [ ] **Step 4:** PASS.
- [ ] **Step 5:** `git commit -m "feat(metrics): exclude unlabeled attempts, report n_unlabeled"`

### Task 4: API — unlabeled identify, label later

**Files:**
- Modify: `app/api.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: Task 1 `process(images, profile)`, Task 2 repo API, Task 3 `labeled`/`n_unlabeled`.
- Produces:
  - `POST /api/identify` (only `images`): calls `process(data, profile="identify")`; stores `labeled=False`, `templates={pid: tid}` from `current_templates`, `true_person_id=None`, `label_template_id=None`. Scored response: `attempt_id, status, query_norm, threshold, top5, matched_person_id, matched_name, frames` (no `correct`). Rejected response unchanged.
  - `PATCH /api/attempts/{id}`: `{"true_person_id": int|null}` → sets label, `labeled=True`, `label_template_id` = snapshot[pid] (fallback: that pid's `template_id` in `scores`; null for stranger). Allowed pids = snapshot keys, else score pids; otherwise 400 `INVALID_LABEL`. `{"labeled": false}` → `labeled=False, true_person_id=None, label_template_id=None`. Response adds `"labeled"`.
  - `GET /api/attempts`: each item gains `labeled`; `candidate_ids` = snapshot keys if snapshot else score pids.
  - `GET /api/stats`: passes `labeled` into `AttemptForStats`; result has `n_unlabeled`.
  - Enroll endpoint calls `process(data, profile="enroll")`.

- [ ] **Step 1: Failing tests** (rewrite existing tests that sent `true_person_id` to identify, e.g. `test_enroll_success_then_identify_correct`, `test_identify_stranger`, `test_identify_label_must_be_enrolled`, `test_patch_label_validation`, `test_stats_uses_current_templates`, `test_rejection_before_reenroll_becomes_stale`, so they identify then PATCH the label; drop `test_identify_label_must_be_enrolled` in favour of the PATCH validation test)

```python
def test_identify_is_unlabeled_and_uses_identify_profile(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    fake.queue(ok_result(unit(0)))
    r = client.post("/api/identify", files=jpegs(5), data={"true_person_id": str(a)}).json()
    assert fake.profiles[-1] == "identify"          # FakePipeline records profile
    assert r["matched_person_id"] == a and r["matched_name"] == "An" and "correct" not in r
    att = client.get("/api/attempts").json()[0]
    assert att["labeled"] is False and att["true_person_id"] is None and att["candidate_ids"] == [a]
    assert client.get("/api/stats").json()["n_unlabeled"] == 1

def test_label_rejected_attempt_as_person(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    fake.queue(fail_result())
    aid = client.post("/api/identify", files=jpegs(5)).json()["attempt_id"]
    r = client.patch(f"/api/attempts/{aid}", json={"true_person_id": a}).json()
    assert r["labeled"] is True
    s = client.get("/api/stats").json()
    assert s["n_unlabeled"] == 0 and s["fta_genuine"] == 1.0

def test_label_after_reenroll_is_stale(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    fake.queue(ok_result(unit(0)))
    aid = client.post("/api/identify", files=jpegs(5)).json()["attempt_id"]
    enrolled_again(client, fake, a, unit(1))         # re-enroll helper (reuse pattern from test_rejection_before_reenroll_becomes_stale)
    client.patch(f"/api/attempts/{aid}", json={"true_person_id": a})
    assert client.get("/api/attempts").json()[0]["stale"] is True

def test_unlabel_and_invalid_label(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    fake.queue(ok_result(unit(0)))
    aid = client.post("/api/identify", files=jpegs(5)).json()["attempt_id"]
    assert client.patch(f"/api/attempts/{aid}", json={"true_person_id": 999}).status_code == 400
    client.patch(f"/api/attempts/{aid}", json={"true_person_id": None})
    assert client.get("/api/stats").json()["n_unlabeled"] == 0
    assert client.patch(f"/api/attempts/{aid}", json={"labeled": False}).json()["labeled"] is False
    assert client.get("/api/stats").json()["n_unlabeled"] == 1

def test_old_labeled_row_still_relabelable(client, fake, ...):
    # insert an attempt via repo.add_attempt(labeled=True, templates=None, scores=[...]) and PATCH a score pid → 200
```

- [ ] **Step 2:** `uv run pytest tests/test_api.py -q` → FAIL.
- [ ] **Step 3:** Implement; `FakePipeline.process(images, profile="enroll")` appends to `self.profiles`.
- [ ] **Step 4:** `uv run pytest -q` → all PASS.
- [ ] **Step 5:** `git commit -m "feat(api): unlabeled identify with template snapshot; label on stats"`

### Task 5: Loose evaluator and session reducer (pure JS)

**Files:**
- Modify: `static/js/guidance.js`
- Create: `static/js/session.js`
- Test: `tests_js/guidance.test.mjs`, `tests_js/session.test.mjs`

**Interfaces:**
- Produces in `guidance.js`:
  - `LOOSE = { minWidth: 0.12, maxYaw: 30, maxPitch: 25, maxRoll: 25, minBrightness: 50, maxBrightness: 220, minSharpness: 30, settleMs: 300, collectMs: 1000, nFrames: 5, minGap: 4, loseMs: 300 }`
  - `LOOSE_MESSAGES` with codes `NO_FACE` "Không thấy khuôn mặt", `MULTI` (Global Constraints copy), `EDGE` "Khuôn mặt bị khuất mép khung", `FAR` "Ngồi gần camera hơn một chút", `POSE` "Hãy nhìn về phía camera", `DARK`, `BRIGHT`, `BLUR` (reuse `MESSAGES` text), `OK` "Đang nhận diện…".
  - `evaluateLoose({ faces, brightness, sharpness }, cfg = LOOSE) -> { code }`, priority NO_FACE, MULTI, EDGE (any box coord < 0 or > 1), FAR, POSE, DARK, BRIGHT, BLUR, OK. Position elsewhere never matters.
- Produces in `session.js`:
  - `SESSION = { maxBelow: 3, timeoutMs: 30000, retryDelayMs: 500 }`
  - `newSession(now) -> { start, attempts: 0, below: 0, outcome: null }`
  - `onResult(s, resp, now) -> s'`: increments `attempts`; `resp.status === "scored" && resp.matched_person_id != null` → `outcome = { kind: "identified", personId, name: resp.matched_name, resp }`; scored & null match → `below + 1`, at `maxBelow` → `{ kind: "unknown", resp }`; rejected → no outcome unless timed out. Then if still no outcome and `now - start >= timeoutMs` → `{ kind: "timeout", multi: false }`. An `identified` result always wins, even after the deadline.
  - `onTick(s, now, faceCount) -> s'`: if no outcome and timed out → `{ kind: "timeout", multi: faceCount >= 2 }`.
  - `outcomeMessage(outcome) -> string` using the Global Constraints copy (identified → name).
  Reducers never mutate input.

- [ ] **Step 1: Failing tests**

```js
// guidance.test.mjs
test("loose: off-centre and moderate turn are OK", () => {
  assert.equal(evaluateLoose({ faces: [face(.2, .3, .2, { yaw: 25, pitch: 20, roll: 20 })], ...ok }).code, "OK");
});
test("loose: priorities", () => {
  assert.equal(evaluateLoose({ faces: [], ...ok }).code, "NO_FACE");
  assert.equal(evaluateLoose({ faces: [face(.5, .5, .3), face(.2, .2, .1)], ...ok }).code, "MULTI");
  assert.equal(evaluateLoose({ faces: [face(.05, .5, .2)], ...ok }).code, "EDGE");
  assert.equal(evaluateLoose({ faces: [face(.5, .5, .1)], ...ok }).code, "FAR");
  assert.equal(evaluateLoose({ faces: [face(.5, .5, .3, { yaw: 35, pitch: 0, roll: 0 })], ...ok }).code, "POSE");
  assert.equal(evaluateLoose({ faces: [face(.5, .5, .3)], brightness: 40, sharpness: 200 }).code, "DARK");
  assert.equal(evaluateLoose({ faces: [face(.5, .5, .3)], brightness: 120, sharpness: 20 }).code, "BLUR");
});
test("strict evaluate unchanged for the same off-centre face", () => {
  assert.notEqual(evaluate({ faces: [face(.2, .3, .2)], ...ok }).code, "OK");
});

// session.test.mjs
const scored = (pid, name) => ({ status: "scored", matched_person_id: pid, matched_name: name });
test("identified ends session", () => {
  const s = onResult(newSession(0), scored(1, "An"), 1000);
  assert.deepEqual([s.outcome.kind, s.outcome.name, s.attempts], ["identified", "An", 1]);
});
test("rejected retries, no outcome", () => {
  assert.equal(onResult(newSession(0), { status: "rejected" }, 1000).outcome, null);
});
test("three below-threshold → unknown", () => {
  let s = newSession(0);
  for (let i = 0; i < 2; i++) s = onResult(s, scored(null), 1000 * (i + 1));
  assert.equal(s.outcome, null);
  assert.equal(onResult(s, scored(null), 3000).outcome.kind, "unknown");
});
test("timeout on tick, flags multi", () => {
  assert.equal(onTick(newSession(0), 29999, 1).outcome, null);
  assert.deepEqual(onTick(newSession(0), 30000, 2).outcome, { kind: "timeout", multi: true });
});
test("result after timeout: identified wins, rejected → timeout", () => {
  assert.equal(onResult(newSession(0), scored(1, "An"), 31000).outcome.kind, "identified");
  assert.equal(onResult(newSession(0), { status: "rejected" }, 31000).outcome.kind, "timeout");
});
test("outcome messages", () => {
  assert.equal(outcomeMessage({ kind: "unknown" }), "Không nhận ra");
  assert.equal(outcomeMessage({ kind: "timeout", multi: true }), "Không nhận diện được: có nhiều hơn một khuôn mặt");
  assert.equal(outcomeMessage({ kind: "timeout", multi: false }), "Không nhận diện được, hãy thử lại");
});
```

- [ ] **Step 2:** `node --test tests_js/*.test.mjs` → new tests FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `node --test tests_js/*.test.mjs` → all PASS.
- [ ] **Step 5:** `git commit -m "feat(js): loose evaluator and identify session reducer"`

### Task 6: Identify page — session mode in capture and UI

**Files:**
- Modify: `static/js/capture.js`, `static/js/identify.js`, `static/js/api.js`, `static/identify.html`, `static/css/style.css`

**Interfaces:**
- Consumes: Task 5 `evaluateLoose`, `LOOSE`, `LOOSE_MESSAGES`, `selectFrames`; `session.js` reducers; Task 4 identify response.
- Produces:
  - `new FaceCapture(video, overlay, { mode: "identify", onGuide, onFrames, onFaces })` — `mode` defaults to `"enroll"` (current behaviour untouched). In identify mode: `evaluateLoose`; state `settle` (needs `LOOSE.settleMs` of continuous OK) → `collect` (`LOOSE.collectMs`, aborted back to settle if code ≠ OK for > `LOOSE.loseMs`, immediately on MULTI); no oval or darkening; draws a mirrored box per face (green when the single face is OK, red otherwise, all red when MULTI); `onFaces(count)` every processed frame.
  - `api.identify(blobs)` — no label argument.

- [ ] **Step 1:** `identify.html`: remove the label select and its help text; button "Bắt đầu nhận diện" (always enabled); "Nhận diện lại" replaces "Quét tiếp"; add `<div id="multi" class="banner warn hidden">` above the camera with the multi-face copy; keep threshold slider and "Tắt camera"; session panel becomes a recent-sessions list.
- [ ] **Step 2:** `identify.js`: on start → `newSession(performance.now())`, `capture.start()`; `onFaces(n)` toggles `#multi` and calls `onTick`; `onFrames` → `api.identify`, `onResult`; no outcome → after `SESSION.retryDelayMs` `capture.start()` again; outcome → `capture.close()`, render result (name large or `outcomeMessage`, score, top-5 of final attempt, frames via `renderFrames`), prepend to recent list (time, result text, attempts; keep 20), link to `/stats.html`. Guide text shows `LOOSE_MESSAGES[code]` and "(lần N)". A network error ends the session with the error message and shows "Nhận diện lại".
- [ ] **Step 3:** `capture.js` identify mode as specified above; enroll path must not change.
- [ ] **Step 4:** `node --test tests_js/*.test.mjs && uv run pytest -q` → PASS. Then manual check with `uv run uvicorn app.main:app --port 8000`:
  - Sit off-centre / slightly far / head turned ~20° → identified without guidance prompts.
  - Second person enters → red boxes on both + banner; no `/api/identify` request in DevTools while 2 faces; leaving → resumes.
  - Unregistered person → "Không nhận ra" after 3 scored attempts (3 requests in Network).
  - Cover camera 30 s → timeout message; with 2 faces at the deadline → multi timeout message.
  - Enroll page unchanged (oval, guidance, strict).
- [ ] **Step 5:** `git commit -m "feat(identify): loose self-retrying identify session, multi-face notice"`

### Task 7: Stats page labeling and README

**Files:**
- Modify: `static/js/stats.js`, `static/stats.html`, `static/css/style.css`, `README.md`

**Interfaces:**
- Consumes: Task 4 `labeled`, `candidate_ids`, `n_unlabeled`, PATCH bodies.

- [ ] **Step 1:** Label select: first option `— chưa gắn nhãn —` (selected when `!a.labeled`, change → PATCH `{labeled: false}`), then "Người lạ" (selected only when `a.labeled && a.true_person_id == null`), then candidates. Unlabeled rows get class `unlabeled` (highlighted). Checkbox "Chỉ hiện chưa gắn nhãn" filters the table client-side. Tile "Chưa gắn nhãn: N" from `s.n_unlabeled`.
- [ ] **Step 2:** README: replace evaluation steps 2–3 with: run identify sessions (no label), then label each attempt on Stats (person or "Người lạ"); only labeled attempts count; note that a session retries up to 3 times, so per-session false accepts exceed the per-attempt FAR shown. Update the manual camera checklist for identify per Task 6 Step 4.
- [ ] **Step 3:** Manual: identify twice, open Stats → 2 unlabeled highlighted, tile shows 2; label one → tile 1, metrics update; filter works.
- [ ] **Step 4:** `uv run pytest -q && node --test tests_js/*.test.mjs` → PASS.
- [ ] **Step 5:** `git commit -m "feat(stats): label attempts after the fact; docs"`
