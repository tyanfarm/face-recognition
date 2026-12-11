# Admin login + Bearer auth (thay demo_mode)

Short design (small change). Supersedes the "Auth" row of `2026-12-10-server-side-capture-design.md` §11.

## Why

`demo_mode` let any same-origin request in without a key. The user wants every API request to carry a key,
sent the standard way, and the demo pages to get that key by logging in as admin instead of a bypass.

## Goals

- Remove `demo_mode` (setting, config key, code path, tests, docs).
- Every route except static files, `/api/health` and `POST /auth/login` needs `Authorization: Bearer <key>`,
  where `<key>` is one of `api_keys` / `FACE_API_KEY` (renamed from `FACE_API_KEYS`; read from env or the `.env` next to `config.toml`). `x-api-key` is no longer accepted.
- Demo pages: admin logs in once with username + password; the pages then send the key on every request.

## Non-goals / anti-goals

- No sessions, tokens or expiry (option B was declined). No users table, no roles.
- No rate limit on login (local demo); passwords are compared in constant time only.
- The admin password must never be in `config.toml` or git.

## Approaches

- **A. Login returns a real API key (chosen by the user).** Simple; the key sits in the browser's storage.
- B. Login returns a short-lived signed token accepted as Bearer. Safer if leaked; ~30 more lines + a signing secret.
  Declined.

## Design

**Config.** New settings `admin_user`, `admin_password`, read only from env `FACE_ADMIN_USER`,
`FACE_ADMIN_PASSWORD` (`.env.example` lists them, empty). `demo_mode` is deleted.

**`POST /auth/login`** body `{"username", "password"}` (no auth):
- admin not configured (either env empty) or no `api_keys` → 503 `{code: "LOGIN_DISABLED"}`.
- wrong username or password (`hmac.compare_digest` on both) → 401 `{code: "INVALID_LOGIN"}`.
- OK → 200 `{"api_key": api_keys[0]}`.

**Auth check.** `principal(s, authorization)` parses `Bearer <key>` (scheme case-insensitive) and returns
`"key:<sha8>"` or None. REST: from the `Authorization` header. WS `/faces/stream`: from the `Authorization`
header, or — because browsers cannot set headers on a WebSocket — from the subprotocol pair
`Sec-WebSocket-Protocol: bearer, <key>`; when the subprotocol is used the server accepts with
`subprotocol="bearer"` (otherwise the browser drops the connection). Rejections stay 401 `UNAUTHORIZED`
at the handshake, message changed to mention the Bearer key.

**Frontend.** New `static/js/auth.js`: key kept in `sessionStorage` (per tab, cleared on close).
If no key, every demo page (index, enroll, identify, stats) shows a login form instead of its content.
`api.js` adds `Authorization: Bearer` to every call; any 401 clears the key and shows the login form again.
`facestream.js` opens the WS with `["bearer", key]`. A "Đăng xuất" link clears the key.

**Tests and docs.** Update `test_auth`, `test_api`, `test_ws` (header form + subprotocol form, x-api-key
rejected, login 200/401/503), `smoke_stream.py` (sets admin env + key, logs in through the form), README
auth section and manual checklist.

## Left to the builder

Exact login form markup/CSS; where the logout link sits on each page.
