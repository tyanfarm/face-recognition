"""Căn chỉnh khuôn mặt về 112×112 và chuyển thành tensor đầu vào AdaFace."""
from __future__ import annotations

import cv2
import numpy as np

# Vị trí 5 điểm (mắt trái, mắt phải, mũi, khoé miệng trái, phải) trên ảnh 112×112 chuẩn ArcFace.
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)


def align_face(img_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Similarity transform 5 điểm → ảnh BGR uint8 112×112."""
    M, _ = cv2.estimateAffinePartial2D(
        np.asarray(kps, np.float32), ARCFACE_TEMPLATE, method=cv2.LMEDS
    )
    if M is None:
        raise ValueError("Không ước lượng được phép biến đổi căn chỉnh")
    return cv2.warpAffine(img_bgr, M, (112, 112), borderValue=0)


def to_model_input(aligned_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 112×112 → float32 [3,112,112], RGB, (x/255−0.5)/0.5.

    Model AdaFace tự đảo RGB→BGR bên trong, nên ở đây đưa vào RGB và KHÔNG đảo thêm.
    """
    rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    x = (rgb / 255.0 - 0.5) / 0.5
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)
