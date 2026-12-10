"""Kiểu dữ liệu và mã lỗi dùng chung của pipeline."""
from __future__ import annotations

from enum import Enum


class RejectCode(str, Enum):
    INVALID_IMAGE = "INVALID_IMAGE"
    NO_FACE = "NO_FACE"
    MULTIPLE_FACES = "MULTIPLE_FACES"
    FACE_TOO_SMALL = "FACE_TOO_SMALL"
    LOW_QUALITY = "LOW_QUALITY"
    NOT_ENOUGH_GOOD_FRAMES = "NOT_ENOUGH_GOOD_FRAMES"
    PERSON_NOT_FOUND = "PERSON_NOT_FOUND"
    INVALID_LABEL = "INVALID_LABEL"
    NAME_TAKEN = "NAME_TAKEN"
    INVALID_NAME = "INVALID_NAME"
    TOO_MANY_IMAGES = "TOO_MANY_IMAGES"


MESSAGES: dict[RejectCode, str] = {
    RejectCode.INVALID_IMAGE: "Ảnh không hợp lệ",
    RejectCode.NO_FACE: "Không thấy rõ khuôn mặt",
    RejectCode.MULTIPLE_FACES: "Chỉ để một người trong khung",
    RejectCode.FACE_TOO_SMALL: "Khuôn mặt quá nhỏ, hãy lại gần hơn",
    RejectCode.LOW_QUALITY: "Ảnh chất lượng thấp (mờ/tối/nghiêng)",
    RejectCode.NOT_ENOUGH_GOOD_FRAMES: "Không đủ ảnh tốt, vui lòng quét lại",
    RejectCode.PERSON_NOT_FOUND: "Không tìm thấy người này",
    RejectCode.INVALID_LABEL: "Nhãn không hợp lệ",
    RejectCode.NAME_TAKEN: "Tên đã tồn tại",
    RejectCode.INVALID_NAME: "Tên không hợp lệ",
    RejectCode.TOO_MANY_IMAGES: "Quá nhiều ảnh",
}
