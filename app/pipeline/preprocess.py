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


def similarity_matrix(kps: np.ndarray) -> np.ndarray:
    """Similarity transform bình phương tối thiểu (Umeyama) trên cả 5 điểm → ma trận 2×3.

    Giống `SimilarityTransform.estimate` mà insightface `norm_crop` dùng. Không dùng estimator robust
    (LMEDS/RANSAC) vì chúng có thể bỏ bớt điểm và cho ảnh căn chỉnh khác chuẩn.
    """
    src = np.asarray(kps, np.float64)
    dst = ARCFACE_TEMPLATE.astype(np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s_c, d_c = src - mu_s, dst - mu_d
    cov = d_c.T @ s_c / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    var_s = (s_c ** 2).sum() / len(src)
    scale = np.trace(np.diag(S) @ D) / var_s
    t = mu_d - scale * R @ mu_s
    return np.hstack([scale * R, t[:, None]])


def align_face(img_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Similarity transform 5 điểm → ảnh BGR uint8 112×112."""
    M = similarity_matrix(kps)
    return cv2.warpAffine(img_bgr, M, (112, 112), borderValue=0)


def to_model_input(aligned_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 112×112 → float32 [3,112,112], RGB, (x/255−0.5)/0.5.

    Model AdaFace tự đảo RGB→BGR bên trong, nên ở đây đưa vào RGB và KHÔNG đảo thêm.
    """
    rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    x = (rgb / 255.0 - 0.5) / 0.5
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)
