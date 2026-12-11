"""Ước lượng hướng đầu từ 5 landmark SCRFD bằng cv2.solvePnP (spec §5.1 bước 5)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

# Mắt trái ảnh, mắt phải ảnh, mũi, khoé miệng trái, phải. Đơn vị px template 112; y xuống, z ra xa camera.
MODEL_5PT = np.array(
    [[-17.6, -20.3, 0.0], [17.6, -20.3, 0.0], [0.0, 0.0, -12.0], [-14.6, 20.4, 0.0], [14.6, 20.4, 0.0]],
    dtype=np.float64,
)


@dataclass
class Pose:
    yaw: float
    pitch: float
    roll: float


def _wrap(a: float) -> float:
    """Đưa góc về [-90, 90] (RQDecomp có thể trả nghiệm lệch 180°)."""
    a = (a + 180.0) % 360.0 - 180.0
    if a > 90:
        a -= 180
    elif a < -90:
        a += 180
    return a


def estimate_pose(kps: np.ndarray, img_w: int, img_h: int) -> Pose:
    pts = np.asarray(kps, np.float64).reshape(5, 2)
    f = float(max(img_w, img_h))
    # Principal point at the landmark centroid: the pose is relative to the line of sight, so a frontal
    # face off the image centre is not read as turned (spec §5.1 step 5 is appearance-based too).
    pcx, pcy = pts.mean(0)
    K = np.array([[f, 0, pcx], [0, f, pcy], [0, 0, 1]], np.float64)
    ok, rvec, _ = cv2.solvePnP(MODEL_5PT, pts, K, None, flags=cv2.SOLVEPNP_SQPNP)   # EPnP jitters ~10° on 5 near-coplanar points
    if not ok:
        yaw = pitch = 90.0
    else:
        R, _ = cv2.Rodrigues(rvec)
        angles = cv2.RQDecomp3x3(R)[0]
        pitch, yaw = _wrap(angles[0]), _wrap(angles[1])
    (lx, ly), (rx, ry) = pts[0], pts[1]
    roll = math.degrees(math.atan2(ry - ly, rx - lx))
    return Pose(yaw=float(yaw), pitch=float(pitch), roll=float(roll))
