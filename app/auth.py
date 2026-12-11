"""Auth bằng API key gửi qua `Authorization: Bearer <key>` (WS: header, hoặc subprotocol `bearer, <key>`)."""
from __future__ import annotations

import hashlib
import hmac

from fastapi import Request

from .config import Settings
from .pipeline.types import MESSAGES, RejectCode


class Unauthorized(Exception):
    pass


def _eq(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())


def bearer_key(authorization: str | None) -> str | None:
    """`Bearer <key>` (scheme không phân biệt hoa thường) → key; sai dạng → None."""
    if not authorization:
        return None
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1]


def ws_key(headers) -> tuple[str | None, bool]:
    """Key của WS handshake: header Authorization trước; không có thì subprotocol `bearer, <key>`.

    Trả (key, dùng_subprotocol). Trình duyệt không đặt được header cho WebSocket nên demo dùng subprotocol.
    """
    key = bearer_key(headers.get("authorization"))
    if key:
        return key, False
    protos = [p.strip() for p in (headers.get("sec-websocket-protocol") or "").split(",") if p.strip()]
    if len(protos) >= 2 and protos[0].lower() == "bearer":
        return protos[1], True
    return None, False


def principal(s: Settings, key: str | None) -> str | None:
    """Danh tính để đếm kết nối: "key:<sha8>" cho key hợp lệ, None nếu bị từ chối."""
    if not key:
        return None
    for k in s.api_keys:
        if _eq(key, k):
            return "key:" + hashlib.sha256(key.encode()).hexdigest()[:8]
    return None


def login_ok(s: Settings, username: str, password: str) -> bool:
    """So khớp thời gian hằng cả hai trường (không dừng sớm ở username)."""
    u, p = _eq(username, s.admin_user), _eq(password, s.admin_password)
    return u and p


def unauthorized_body() -> dict:
    return {"code": RejectCode.UNAUTHORIZED.value, "message": MESSAGES[RejectCode.UNAUTHORIZED]}


def require_key(request: Request) -> str:
    p = principal(request.app.state.settings, bearer_key(request.headers.get("authorization")))
    if p is None:
        raise Unauthorized()
    return p
