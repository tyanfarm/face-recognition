"""Kiểu dữ liệu và mã lỗi dùng chung của pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class RejectCode(str, Enum):
    INVALID_IMAGE = "INVALID_IMAGE"
    NO_FACE = "NO_FACE"
    MULTIPLE_FACES = "MULTIPLE_FACES"
    FACE_TOO_SMALL = "FACE_TOO_SMALL"
    LOW_QUALITY = "LOW_QUALITY"
    NOT_ENOUGH_GOOD_FRAMES = "NOT_ENOUGH_GOOD_FRAMES"
    USER_NOT_FOUND = "USER_NOT_FOUND"
    INVALID_LABEL = "INVALID_LABEL"
    USER_ID_TAKEN = "USER_ID_TAKEN"
    INVALID_USER_ID = "INVALID_USER_ID"
    INVALID_NAME = "INVALID_NAME"
    TOO_MANY_IMAGES = "TOO_MANY_IMAGES"


MESSAGES: dict[RejectCode, str] = {
    RejectCode.INVALID_IMAGE: "Ảnh không hợp lệ",
    RejectCode.NO_FACE: "Không thấy rõ khuôn mặt",
    RejectCode.MULTIPLE_FACES: "Chỉ để một người trong khung",
    RejectCode.FACE_TOO_SMALL: "Khuôn mặt quá nhỏ, hãy lại gần hơn",
    RejectCode.LOW_QUALITY: "Ảnh chất lượng thấp (mờ/tối/nghiêng)",
    RejectCode.NOT_ENOUGH_GOOD_FRAMES: "Không đủ ảnh tốt, vui lòng quét lại",
    RejectCode.USER_NOT_FOUND: "Không tìm thấy người dùng này",
    RejectCode.INVALID_LABEL: "Nhãn không hợp lệ",
    RejectCode.USER_ID_TAKEN: "user_id đã tồn tại",
    RejectCode.INVALID_USER_ID: "user_id không hợp lệ (1–64 ký tự: chữ, số, . _ @ -; bắt đầu bằng chữ hoặc số)",
    RejectCode.INVALID_NAME: "Tên không hợp lệ",
    RejectCode.TOO_MANY_IMAGES: "Quá nhiều ảnh",
}


class FrameCode(str, Enum):
    """Mã hướng dẫn theo từng frame (spec §4.3)."""
    NO_FACE = "NO_FACE"
    MULTI = "MULTI"
    EDGE = "EDGE"
    FAR = "FAR"
    NEAR = "NEAR"
    MOVE_LEFT = "MOVE_LEFT"
    MOVE_RIGHT = "MOVE_RIGHT"
    MOVE_UP = "MOVE_UP"
    MOVE_DOWN = "MOVE_DOWN"
    POSE = "POSE"
    DARK = "DARK"
    BRIGHT = "BRIGHT"
    BLUR = "BLUR"
    LOW_QUALITY = "LOW_QUALITY"
    INVALID_IMAGE = "INVALID_IMAGE"
    FRAME_TOO_LARGE = "FRAME_TOO_LARGE"
    OK = "OK"


FRAME_MESSAGES: dict[FrameCode, str] = {
    FrameCode.NO_FACE: "Không thấy khuôn mặt",
    FrameCode.MULTI: "Chỉ để một người trong khung",
    FrameCode.EDGE: "Khuôn mặt bị khuất mép khung",
    FrameCode.FAR: "Đưa mặt lại gần hơn",
    FrameCode.NEAR: "Lùi ra xa một chút",
    FrameCode.MOVE_LEFT: "Dịch sang trái",
    FrameCode.MOVE_RIGHT: "Dịch sang phải",
    FrameCode.MOVE_UP: "Dịch lên trên",
    FrameCode.MOVE_DOWN: "Dịch xuống dưới",
    FrameCode.POSE: "Nhìn thẳng vào camera",
    FrameCode.DARK: "Thiếu sáng, hãy ra chỗ sáng hơn",
    FrameCode.BRIGHT: "Quá sáng",
    FrameCode.BLUR: "Giữ yên",
    FrameCode.LOW_QUALITY: "Ảnh chưa đủ rõ, giữ yên và nhìn thẳng",
    FrameCode.INVALID_IMAGE: "Ảnh không hợp lệ",
    FrameCode.FRAME_TOO_LARGE: "Ảnh không hợp lệ",
    FrameCode.OK: "Giữ yên…",
}


@dataclass
class FrameResult:
    index: int
    ok: bool
    reason: RejectCode | None = None
    det_score: float | None = None
    norm: float | None = None
    embedding: np.ndarray | None = None  # đã L2-normalize

    def to_public(self) -> dict:
        return {
            "index": self.index,
            "accepted": self.ok,
            "code": self.reason.value if self.reason else None,
            "message": MESSAGES[self.reason] if self.reason else None,
            "det_score": None if self.det_score is None else float(self.det_score),
            "norm": None if self.norm is None else float(self.norm),
        }


@dataclass
class AggregateResult:
    ok: bool
    reason: RejectCode | None
    vector: np.ndarray | None
    used_indices: list[int] = field(default_factory=list)
    best_index: int | None = None
    norm: float | None = None  # norm của frame tốt nhất


@dataclass
class ProcessResult:
    frames: list[FrameResult]
    aggregate: AggregateResult
