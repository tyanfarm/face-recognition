"""Độ sáng / độ nét trên ảnh xám của crop đã căn chỉnh (spec §5.1 bước 6)."""
from __future__ import annotations

import cv2
import numpy as np


def brightness(gray: np.ndarray) -> float:
    return float(gray.mean())


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
