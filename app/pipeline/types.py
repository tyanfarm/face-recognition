"""Kiểu dữ liệu và mã lỗi dùng chung của pipeline."""
from __future__ import annotations

from enum import Enum


class RejectCode(str, Enum):
    INVALID_IMAGE = "INVALID_IMAGE"
    NO_FACE = "NO_FACE"
    LOW_QUALITY = "LOW_QUALITY"
    NOT_ENOUGH_GOOD_FRAMES = "NOT_ENOUGH_GOOD_FRAMES"
    USER_NOT_FOUND = "USER_NOT_FOUND"
    INVALID_LABEL = "INVALID_LABEL"
    TOO_MANY_IMAGES = "TOO_MANY_IMAGES"
    FACE_EXISTS = "FACE_EXISTS"
    UNAUTHORIZED = "UNAUTHORIZED"
    INVALID_REQUEST = "INVALID_REQUEST"
    TIMEOUT = "TIMEOUT"
    IDLE = "IDLE"
    TOO_MANY_CONNECTIONS = "TOO_MANY_CONNECTIONS"
    FRAME_TOO_LARGE = "FRAME_TOO_LARGE"
    INVALID_LOGIN = "INVALID_LOGIN"
    LOGIN_DISABLED = "LOGIN_DISABLED"


MESSAGES: dict[RejectCode, str] = {
    RejectCode.INVALID_IMAGE: "Invalid image",
    RejectCode.NO_FACE: "No clear face found",
    RejectCode.LOW_QUALITY: "Low quality image (blurry, dark or tilted)",
    RejectCode.NOT_ENOUGH_GOOD_FRAMES: "Not enough good images, please scan again",
    RejectCode.USER_NOT_FOUND: "User not found",
    RejectCode.INVALID_LABEL: "Invalid label",
    RejectCode.TOO_MANY_IMAGES: "Too many images",
    RejectCode.FACE_EXISTS: "This user already has a face enrolled",
    RejectCode.UNAUTHORIZED: "Missing or invalid API key (Authorization: Bearer)",
    RejectCode.INVALID_REQUEST: "Invalid request",
    RejectCode.TIMEOUT: "Could not capture a good enough image, please try again",
    RejectCode.IDLE: "No images received from the camera",
    RejectCode.TOO_MANY_CONNECTIONS: "Too many concurrent connections",
    RejectCode.FRAME_TOO_LARGE: "Image too large",
    RejectCode.INVALID_LOGIN: "Wrong username or password",
    RejectCode.LOGIN_DISABLED: "Admin account or API key is not configured on the server",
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
