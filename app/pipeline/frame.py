"""Nhận frame: đọc kích thước từ header (trước khi decode), decode, chuẩn hoá (spec §5.1 bước 1)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.pipeline.types import FrameCode

_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_COMMON_RATIOS = (4 / 3, 16 / 9, 1.0)


def image_size(data: bytes) -> tuple[int, int] | None:
    """(w, h) đọc từ JPEG SOFn hoặc PNG IHDR; None nếu không đọc được."""
    if data.startswith(_PNG_SIG):
        if len(data) < 24 or data[12:16] != b"IHDR":
            return None
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if not data.startswith(b"\xff\xd8"):
        return None
    i, n = 2, len(data)
    while i + 4 <= n:
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker == 0xFF:            # padding
            i += 1
            continue
        if marker in (0x01,) or 0xD0 <= marker <= 0xD7:   # markers without length
            i += 2
            continue
        seg_len = int.from_bytes(data[i + 2:i + 4], "big")
        if seg_len < 2:
            return None
        if marker in _SOF:
            if i + 9 > n:
                return None
            h = int.from_bytes(data[i + 5:i + 7], "big")
            w = int.from_bytes(data[i + 7:i + 9], "big")
            return w, h
        if marker in (0xD9, 0xDA):    # EOI / SOS trước SOF
            return None
        i += 2 + seg_len
    return None


def aspect_detail(w: int, h: int) -> str | None:
    lo, hi = min(w, h), max(w, h)
    if lo <= 0:
        return None
    r = hi / lo
    if any(abs(r - c) <= 0.03 * c for c in _COMMON_RATIOS):
        return None
    return f"unusual aspect ratio {r:.2f}, image may be stretched"


@dataclass
class Frame:
    img: np.ndarray          # BGR, cạnh dài ≤ long_side, không phóng to
    src_w: int
    src_h: int
    detail: str | None


@dataclass
class FrameError:
    code: FrameCode
    detail: str


def read_frame(data: bytes, *, max_bytes: int, max_side: int, long_side: int) -> Frame | FrameError:
    if len(data) > max_bytes:
        return FrameError(FrameCode.FRAME_TOO_LARGE, f"frame {len(data)} bytes exceeds max_frame_bytes {max_bytes}")
    size = image_size(data)
    if size is None:
        return FrameError(FrameCode.INVALID_IMAGE, "unreadable image header (JPEG or PNG expected)")
    w, h = size
    if max(w, h) > max_side:
        return FrameError(FrameCode.FRAME_TOO_LARGE, f"frame {w}x{h} exceeds max_frame_side {max_side}")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return FrameError(FrameCode.INVALID_IMAGE, "image could not be decoded")
    sh, sw = img.shape[:2]
    scale = long_side / max(sw, sh)
    if scale < 1:
        img = cv2.resize(img, (max(1, round(sw * scale)), max(1, round(sh * scale))), interpolation=cv2.INTER_AREA)
    return Frame(img=img, src_w=sw, src_h=sh, detail=aspect_detail(sw, sh))
