"""Đọc tham số kiểu "chỉ kiểm tra có mặt" (spec §3.1); dùng chung cho REST và WS."""
from __future__ import annotations

from typing import Literal

from fastapi.responses import JSONResponse

from .pipeline.types import MESSAGES, RejectCode

_TRUE = {"true", "1", "yes"}


def present(v) -> bool:
    return v is not None and str(v).strip() != ""


def read_mode(v) -> Literal["enroll", "search"] | None:
    if not present(v):
        return None
    return "enroll" if str(v).strip().lower() == "enroll" else "search"


def read_bool(v) -> bool:
    return v is not None and str(v).strip().lower() in _TRUE


def read_top_k(v) -> int:
    try:
        k = int(str(v).strip())
    except (TypeError, ValueError):
        return 5
    return max(1, min(20, k))


def read_name(v, user_id: str) -> str:
    name = "" if v is None else str(v).strip()[:100].strip()
    return name or user_id


def missing(field: str) -> JSONResponse:
    return JSONResponse({"code": RejectCode.INVALID_REQUEST.value, "message": MESSAGES[RejectCode.INVALID_REQUEST],
                         "detail": f"missing {field}"}, status_code=422)
