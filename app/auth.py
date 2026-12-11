"""x-api-key auth; demo_mode cho phép request cùng origin không có key (spec §11)."""
from __future__ import annotations

import hashlib
import hmac
from urllib.parse import urlsplit

from fastapi import Request

from .config import Settings
from .pipeline.types import MESSAGES, RejectCode


class Unauthorized(Exception):
    pass


def _same_origin(origin: str | None, host: str | None) -> bool:
    if origin is None:
        return True
    if not host:
        return False
    try:
        netloc = urlsplit(origin).netloc
    except ValueError:
        return False
    return netloc.lower() == host.strip().lower()


def principal(s: Settings, key: str | None, origin: str | None, host: str | None) -> str | None:
    """Danh tính để đếm kết nối: "key:<sha8>" cho key hợp lệ, "demo" cho demo cùng origin, None nếu bị từ chối."""
    if key:
        for k in s.api_keys:
            if hmac.compare_digest(key.encode(), k.encode()):
                return "key:" + hashlib.sha256(key.encode()).hexdigest()[:8]
        return None
    if s.demo_mode and _same_origin(origin, host):
        return "demo"
    return None


def unauthorized_body() -> dict:
    return {"code": RejectCode.UNAUTHORIZED.value, "message": MESSAGES[RejectCode.UNAUTHORIZED]}


def require_key(request: Request) -> str:
    h = request.headers
    p = principal(request.app.state.settings, h.get("x-api-key"), h.get("origin"), h.get("host"))
    if p is None:
        raise Unauthorized()
    return p
