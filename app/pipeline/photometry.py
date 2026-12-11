"""Độ sáng / độ nét trên ảnh xám của crop đã căn chỉnh (spec §5.1 bước 6)."""
from __future__ import annotations

import cv2
import numpy as np


def brightness(gray: np.ndarray) -> float:
    return float(gray.mean())


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def masked_brightness_sharpness(gray: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    """Mean and Laplacian variance over valid pixels only (valid: uint8 mask, 255 = inside the source image).

    The Laplacian is taken only where its 3×3 window is fully valid, so the crop's black border (face near
    the frame edge) is not counted as sharp detail.
    """
    inside = valid > 0
    if not inside.any():
        return 0.0, 0.0
    b = float(gray[inside].mean())
    core = cv2.erode(valid, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if not core.any():
        return b, 0.0
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return b, float(lap[core].var())
