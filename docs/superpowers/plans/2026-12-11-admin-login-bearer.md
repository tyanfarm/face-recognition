# Admin login + Bearer auth Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `demo_mode` and `x-api-key` with `Authorization: Bearer <key>` everywhere, and give the demo pages an admin login that hands them the key.

**Architecture:** `app/auth.py` parses Bearer (header, or WS subprotocol `bearer, <key>`); `POST /auth/login` checks env admin credentials and returns `api_keys[0]`; a new `static/js/auth.js` keeps the key in `sessionStorage`, gates every page behind a login form, and `api.js` / `facestream.js` send it.

**Tech Stack:** FastAPI/Starlette, pytest + TestClient, vanilla JS ES modules, `node --test`, Playwright smoke script.

**Spec:** `docs/superpowers/specs/2026-12-11-admin-login-bearer-design.md`

## Global Constraints

- No `demo_mode` anywhere in code, config, tests, README (docs/superpowers history may keep it).
- Unauthenticated routes: static files, `GET /api/health`, `POST /auth/login`. All else needs `Authorization: Bearer <key>`; `x-api-key` alone → 401 `UNAUTHORIZED`.
- Admin creds only from env `FACE_ADMIN_USER`, `FACE_ADMIN_PASSWORD`; never in `config.toml` (a TOML key `admin_password` must be rejected as unknown).
- Login: 503 `LOGIN_DISABLED` if admin creds or `api_keys` missing; 401 `INVALID_LOGIN` on mismatch (`hmac.compare_digest` on both fields); 200 `{"api_key": api_keys[0]}`.
- WS subprotocol form: client offers `["bearer", key]`; server accepts with `subprotocol="bearer"`.
- UI copy in Vietnamese.

## Review Focus

- Bearer scheme parsing: `bearer`/`BEARER` accepted, `Bearer` with empty key or extra spaces → 401, `Basic …` → 401.
- WS offered `bearer` with no key after it, or a wrong key in the subprotocol → 401 denial, not a crash.
- Admin env set but empty strings → LOGIN_DISABLED, not a login with empty password.
- 401 from any API call in the browser → key cleared and login form shown (no infinite reload loop when the form itself fails).
- `max_connections_per_key` still counts per key for both header and subprotocol connections.

---

### Task 1: Server — Bearer auth, login route, WS subprotocol

**Files:**
- Modify: `app/config.py` (drop `demo_mode`; add `admin_user: str = ""`, `admin_password: str = ""`, filled only from env in `load_settings`, and excluded from TOML keys)
- Modify: `app/auth.py`, `app/api.py`, `app/stream/ws.py`, `app/pipeline/types.py` (codes `INVALID_LOGIN`, `LOGIN_DISABLED` + messages; UNAUTHORIZED message → "Thiếu hoặc sai API key (Authorization: Bearer)")
- Modify: `config.toml` (remove `demo_mode` line)
- Test: `tests/test_auth.py`, `tests/test_api.py`, `tests/test_ws.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `bearer_key(authorization: str | None) -> str | None`; `principal(s: Settings, key: str | None) -> str | None` (`"key:<sha8>"` or None); `require_key(request)` unchanged name; `ws_key(headers) -> tuple[str | None, bool]` (key, used_subprotocol). `POST /auth/login` JSON `{username, password}`.

- [ ] **Step 1: Failing tests**
  - `test_auth.py`: `bearer_key("Bearer k") == "k"`, `bearer_key("bearer k") == "k"`, `bearer_key("Bearer ") is None`, `bearer_key("Basic k") is None`, `bearer_key(None) is None`; `principal(S, "secret")` starts with `key:`; `principal(S, "wrong") is None`; `principal(S, None) is None`.
  - `test_api.py`: client fixture uses `headers={"Authorization": "Bearer k"}`; `test_x_api_key_rejected` (only `x-api-key: k` → 401); delete `test_demo_mode_same_origin_only`; `test_login_ok` (env-free: settings with `admin_user="admin", admin_password="pw"` → 200 `{"api_key": "k"}`, works without auth header); `test_login_wrong` → 401 `INVALID_LOGIN`; `test_login_disabled` (admin empty, or `api_keys=[]`) → 503 `LOGIN_DISABLED`.
  - `test_ws.py`: `connect` sends `Authorization: Bearer <key>`; `test_ws_subprotocol_auth` (`websocket_connect(url, subprotocols=["bearer", "k"])` → receives `ready`, and `ws.accepted_subprotocol == "bearer"`); bad key via subprotocol → denial 401; `x-api-key` header only → denial 401.
  - `test_config.py`: env `FACE_ADMIN_USER`/`FACE_ADMIN_PASSWORD` land in settings; TOML `admin_password = "x"` → ValueError.
- [ ] **Step 2: Run** `uv run pytest tests/test_auth.py tests/test_api.py tests/test_ws.py tests/test_config.py -q` — Expected: FAIL (ImportError `bearer_key`, 401s, unknown `demo_mode` removal).
- [ ] **Step 3: Implement.** WS: read key from `Authorization` header first; else if `sec-websocket-protocol` lists `bearer` followed by a value, use that value and `await ws.accept(subprotocol="bearer")`. Login route registered before the static mount, no auth dependency.
- [ ] **Step 4: Run** `uv run pytest -q` — Expected: all pass.
- [ ] **Step 5: Commit** `feat(auth): Bearer API key, admin login, WS subprotocol; drop demo_mode`

### Task 2: Frontend — login gate, Bearer on every call

**Files:**
- Create: `static/js/auth.js`
- Modify: `static/js/api.js`, `static/js/facestream.js`, `static/js/ui.js` (nav gets "Đăng xuất" when logged in), `static/index.html`, `static/js/enroll.js`, `static/js/identify.js`, `static/js/stats.js`, `static/css/style.css`
- Test: `tests_js/auth.test.mjs`

**Interfaces:**
- Produces (auth.js): `authHeader(key) -> {Authorization: "Bearer <key>"}`; `wsProtocols(key) -> ["bearer", key]`; `getKey()`, `setKey(k)`, `clearKey()` (sessionStorage `faceApiKey`); `requireLogin(): Promise<void>` — resolves when a key exists; otherwise renders a login form into `<main>` (username, password, button "Đăng nhập", error line), posts `/auth/login`, on 200 stores key and `location.reload()`; never resolves while showing the form.
- api.js: every request adds `authHeader(getKey())` when a key exists; on 401 from any URL other than `/auth/login` → `clearKey(); location.reload()`. Add `login(username, password)`.
- facestream.js: `new WebSocket(url, wsProtocols(getKey()))`; a close/denial before `ready` keeps current error path.
- Each page module: `await requireLogin()` before its first API call (index too).

- [ ] **Step 1: Failing test** `tests_js/auth.test.mjs`: `authHeader("k")` deep-equals `{Authorization: "Bearer k"}`; `wsProtocols("k")` deep-equals `["bearer", "k"]`.
- [ ] **Step 2: Run** `node --test tests_js/*.test.mjs` — Expected: FAIL (module not found).
- [ ] **Step 3: Implement** per Interfaces (auth.js must import without touching `sessionStorage`/`document` at module load, so node can import it).
- [ ] **Step 4: Run** `node --test tests_js/*.test.mjs` — Expected: all pass.
- [ ] **Step 5: Commit** `feat(demo): admin login form; pages send Authorization Bearer and WS subprotocol`

### Task 3: Smoke script, env example, README

**Files:**
- Modify: `scripts/smoke_stream.py` (launcher sets `api_keys=["smoke-key"]`, `admin_user="admin"`, `admin_password="smoke-pw"`; before enroll, fill `#login-user`/`#login-pass`, click `#login-btn`, wait for `#user-id`)
- Modify: `.env.example` (`FACE_API_KEYS=`, `FACE_ADMIN_USER=`, `FACE_ADMIN_PASSWORD=`), `.gitignore` (keep `.env`)
- Modify: `README.md` (Auth section: Bearer, login, env vars, WS subprotocol; remove demo_mode from manual checklist)

- [ ] **Step 1: Run** `uv run --no-project --with playwright python scripts/smoke_stream.py` — Expected: `enroll: enrolled`, `search: matched smoke1`, `js errors: 0`.
- [ ] **Step 2: Run** `grep -rn demo_mode app static tests scripts config.toml README.md` — Expected: no output.
- [ ] **Step 3: Commit** `docs: Bearer auth and admin login; smoke test logs in`
